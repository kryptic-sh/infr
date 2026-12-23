//! The kernel-to-precision table, a second and independent statement of what each built kernel
//! computes in (plan 23, S5). Production keeps declaring at the dispatch site
//! ([`crate::recorder::Recorder::math`], [`crate::recorder::Recorder::math_in`],
//! [`crate::recorder::Recorder::rounds`]); when precision recording is enabled
//! (`VulkanBackend::record_precision`), [`crate::precision::PrecisionLog`] consults
//! [`is_f32_router_kernel`] for the plan 23 S5i router exemption, and the tests hold the dispatch
//! declarations against the table.
//!
//! A [`Row`] is a family of build output stems (the names the build script writes as `<stem>.spv`,
//! which are also what [`crate::VulkanBackend::built_kernel_names`] and a dispatch tag's kernel
//! name carry), the compute unit those kernels multiply on, the [`Precision`] descriptors a
//! dispatch of them may declare, the orders their stems sum in ([`Row::orders`]), and the narrow
//! stores they make. Each row has exactly one of a harness case (the test that holds the kernel
//! near its emulation) and a reason there is none yet. [`every_built_kernel_has_a_row`] keeps the
//! table complete: a kernel added to the build list fails it until it has a row.
//!
//! The stems come from the build script's own list (`BUILT_STEMS`), not from a scan of `OUT_DIR`,
//! which it never clears. Every matcher of every row must match a built stem, so a removed kernel
//! shows even inside a row that still covers others.
//!
//! A broad [`Stem::Prefix`] (`add`, `mla`, `native_q4k`) absorbs any new kernel that shares it, so
//! the new kernel inherits that row's unit and descriptors without anyone looking at it. Nothing
//! here catches a wrong unit on such a kernel; [`every_rows_compute_unit_is_the_scans`] does.

use crate::precision::{
    attn_f32, attn_flash, int8, ATTN_F32, ATTN_F32_Q, ATTN_FLASH, ATTN_THREE_PASS,
    ATTN_THREE_PASS_S16, F32_LINEAR, F32_WEIGHT_LINEAR, FP8, INT8_FUSED, Q8_OUTLIER, Q8_PLAIN,
    Q8_ROW, Q8_TWO_CODE,
};
#[cfg(test)]
use infr_core::emulate::order::ReduceOrder;
use infr_core::emulate::order::{Int8Order, Lanes, Term};
use infr_core::precision::{Acc, Act, KvRead, Precision, Weight};

/// One family of build output stems.
#[derive(Clone, Copy, Debug)]
pub(crate) enum Stem {
    /// This stem alone.
    Exact(&'static str),
    /// Every stem that starts with this text.
    Prefix(&'static str),
}

impl Stem {
    fn matches(self, stem: &str) -> bool {
        match self {
            Stem::Exact(name) => stem == name,
            Stem::Prefix(prefix) => stem.starts_with(prefix),
        }
    }
}

/// What a kernel's multiplies run on. Kernels that do no matrix or attention arithmetic of their
/// own (a norm, an activation, a quantizer, a reduce) are [`ComputeUnit::Scalar`]; a kernel that
/// only moves or indexes data has no unit.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum ComputeUnit {
    /// Floating-point cooperative matrices (`coopMatMulAdd` over f16 or bf16).
    Coopmat,
    /// Integer cooperative matrices (int8 operands, int32 accumulators).
    Int8Coopmat,
    /// FP8 (E4M3) cooperative matrices.
    Fp8Coopmat,
    /// Cooperative-vector matrix-vector multiplies.
    CoopVec,
    /// Native bf16 dot products.
    Bf16Dot,
    /// Packed int8 dot products (`dotPacked4x8`).
    Dp4a,
    /// Plain float multiply-adds: the GEMV, the non-cooperative-matrix GEMM and attention.
    Fma,
    /// Other arithmetic that is not a matrix product.
    Scalar,
}

/// A narrower-than-f32 type a kernel writes: the stores whose rounding is part of its precision.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Store {
    F16,
    Bf16,
    /// int8 codes, with the f16 scales they carry where the format has them.
    Int8,
    Fp8,
}

/// One kernel family and what is claimed about it.
#[derive(Debug)]
pub(crate) struct Row {
    /// The build output stems this row covers.
    pub stems: &'static [Stem],
    /// What its multiplies run on, or `None` for a kernel that only moves or indexes data.
    pub unit: Option<ComputeUnit>,
    /// The descriptors a dispatch of these kernels may declare; empty for a kernel that declares
    /// none (everything that is not matrix or attention arithmetic).
    pub allowed: &'static [Precision],
    /// The narrow types these kernels write.
    pub narrow: &'static [Store],
    /// Whether this row marks a router kernel family (plan 23 S5i): a router dispatch using a
    /// stem of this row is exempt from [`infr_core::precision::PhaseMath::mixed`] only when this
    /// is `true`, the row allows only f32 activations with f32 weights, and the dispatch's
    /// [`infr_core::precision::OpRole`] is [`infr_core::precision::OpRole::Router`].
    pub router: bool,
    /// The order each of these kernels sums in, read from its shader, with the stems that sum in
    /// it; a stem in no list states none. It is the kernel's own part, whatever the device: a
    /// backend declares it only where the driver's part is measured, so a dispatch may declare
    /// no order, but never one its stem does not state.
    pub orders: &'static [(Int8Order, &'static [&'static str])],
    /// The harness case that holds these kernels near their emulation.
    pub case: Option<&'static str>,
    /// Why there is no case: a gap names its sub-slice or backlog entry.
    pub reason: Option<&'static str>,
}

impl Row {
    fn matches(&self, stem: &str) -> bool {
        self.stems.iter().any(|s| s.matches(stem))
    }

    /// The order [`Row::orders`] states for the kernel `stem`.
    #[cfg(test)]
    pub(crate) fn order_of(&self, stem: &str) -> Option<Int8Order> {
        self.orders
            .iter()
            .find(|(_, stems)| stems.contains(&stem))
            .map(|&(order, _)| order)
    }

    /// `true` when this row marks a router kernel and allows strictly f32 activations with f32
    /// weights (`Precision::is_f32_linear`).
    pub(crate) fn is_f32_router(&self) -> bool {
        self.router && !self.allowed.is_empty() && self.allowed.iter().all(|p| p.is_f32_linear())
    }

    /// The row as a failure message names it: its position and first matcher.
    #[cfg(test)]
    fn name(&self, index: usize) -> String {
        match self.stems.first() {
            Some(first) => format!("row {index} ({first:?}, ..)"),
            None => format!("row {index} (no stems)"),
        }
    }
}

/// The int8 lanes' order over `lanes` lanes per output, each block's term formed as `term`:
/// `native_mmv_mrow.comp`'s `-DOUTS4` builds take each output over 16 lanes
/// (`subgroupClusteredAdd(.., 16)`), its two-output builds over the 64 of the workgroup.
const fn int8_lanes(lanes: usize, term: Term) -> Int8Order {
    Int8Order {
        lanes: Lanes::Strided(lanes),
        term,
    }
}

/// The reason of a row whose case a later sub-slice of plan 23 S5 adds, with an optional note on
/// what is unsettled about the row.
macro_rules! pending {
    ($slice:literal) => {
        Some(concat!("no per-kernel case yet (plan 23 ", $slice, ")"))
    };
    ($slice:literal, $note:literal) => {
        Some(concat!(
            "no per-kernel case yet (plan 23 ",
            $slice,
            "); ",
            $note
        ))
    };
}

/// An f16-operand kernel over a weight of another format, decoded and staged to f16.
const F16_STAGED: &[Precision] = &[Precision::Linear {
    act: Act::F16,
    weight: Weight::F16 { exact: false },
    acc: Acc::F32,
}];

/// An f16-operand kernel over a weight that is f16 already.
const F16_EXACT: &[Precision] = &[Precision::Linear {
    act: Act::F16,
    weight: Weight::F16 { exact: true },
    acc: Acc::F32,
}];

/// A bf16 kernel over a bf16 weight.
const BF16_OPERAND: &[Precision] = &[Precision::Linear {
    act: Act::Bf16,
    weight: Weight::Bf16 { exact: true },
    acc: Acc::F32,
}];

/// Flash attention over a quantized cache decoded to f16 in registers.
const FLASH_INLINE: &[Precision] = &[attn_flash(KvRead::F16Inline, KvRead::F16Inline)];

/// Split-K decode attention over a quantized cache decoded to f16 in registers.
const ATTN_INLINE: &[Precision] = &[attn_f32(KvRead::F16Inline, KvRead::F16Inline)];

/// Every built kernel family. A stem matches exactly one row.
pub(crate) static TABLE: &[Row] = &[
    Row {
        stems: &[
            Stem::Exact("attn_qk"),
            Stem::Exact("attn_qk_warp"),
        ],
        unit: Some(ComputeUnit::Coopmat),
        allowed: &[ATTN_THREE_PASS],
        narrow: &[],
        router: false,
        orders: &[],
        case: None,
        reason: Some("no per-kernel case yet: the three-pass attention (f32 scores, f16 P, scaled Q), which the reference does not follow yet (B-S5F-LEFT)"),
    },
    Row {
        stems: &[
            Stem::Exact("attn_qk_s16"),
            Stem::Exact("attn_qk_warp_s16"),
        ],
        unit: Some(ComputeUnit::Coopmat),
        allowed: &[ATTN_THREE_PASS_S16],
        narrow: &[Store::F16],
        router: false,
        orders: &[],
        case: None,
        reason: Some("no per-kernel case yet: the three-pass attention with f16 scores (the fallback for a tile too big to bind), which the reference does not follow yet (B-S5F-LEFT)"),
    },
    Row {
        stems: &[
            Stem::Exact("attn_pv"),
            Stem::Exact("attn_pv_warp"),
        ],
        unit: Some(ComputeUnit::Coopmat),
        allowed: &[ATTN_THREE_PASS, ATTN_THREE_PASS_S16],
        narrow: &[],
        router: false,
        orders: &[],
        case: None,
        reason: Some("no per-kernel case yet: the three-pass attention (f32 or f16 scores, f16 P, scaled Q), which the reference does not follow yet (B-S5F-LEFT)"),
    },
    Row {
        stems: &[
            Stem::Exact("attn_softmax"),
            Stem::Exact("attn_softmax_s16"),
        ],
        unit: Some(ComputeUnit::Scalar),
        allowed: &[],
        narrow: &[Store::F16],
        router: false,
        orders: &[],
        case: None,
        reason: Some("no per-kernel case yet: the three-pass attention's softmax over f32 or f16 scores and its f16 P store (B-S5F-LEFT)"),
    },
    // Named under `attn_decode` (each row carries one case id); `attn_mrows` also dispatches
    // `attn_combine`.
    Row {
        stems: &[
            Stem::Exact("attn_combine"),
        ],
        unit: Some(ComputeUnit::Scalar),
        allowed: &[],
        narrow: &[],
        router: false,
        orders: &[],
        case: Some("attn_decode"),
        reason: None,
    },
    Row {
        stems: &[
            Stem::Exact("attn_flash_combine"),
        ],
        unit: Some(ComputeUnit::Scalar),
        allowed: &[],
        narrow: &[],
        router: false,
        orders: &[],
        case: Some("attn_flash"),
        reason: None,
    },
    Row {
        stems: &[
            Stem::Exact("attn_combine_live"),
            Stem::Exact("attn_pv_reduce"),
            Stem::Exact("attn_temp"),
        ],
        unit: Some(ComputeUnit::Scalar),
        allowed: &[],
        narrow: &[],
        router: false,
        orders: &[],
        case: None,
        reason: Some("no per-kernel case yet: the replay combine (_live), the three-pass attention's P·V reduce and the attention temperature scale (B-S5F-LEFT)"),
    },
    Row {
        stems: &[
            Stem::Exact("attn_live"),
        ],
        unit: None,
        allowed: &[],
        narrow: &[],
        router: false,
        orders: &[],
        case: None,
        reason: Some("no per-kernel case yet: the replay prologue, which only computes the live chunk grid (B-S5F-LEFT)"),
    },
    Row {
        stems: &[
            Stem::Prefix("attn_flash_partial_deq_"),
            Stem::Prefix("attn_flash_warp_deq_"),
        ],
        unit: Some(ComputeUnit::Coopmat),
        allowed: FLASH_INLINE,
        narrow: &[],
        router: false,
        orders: &[],
        case: None,
        reason: Some("no per-kernel case yet: dequant-in-flash over Q4/Q5 block caches (B-S5F-LEFT)"),
    },
    Row {
        stems: &[
            // The case runs a `_bm32` build only where the 64-row tile does not fit the
            // device's shared memory (B-S5F-LEFT).
            Stem::Exact("attn_flash_own"),
            Stem::Exact("attn_flash_own_bm32"),
            Stem::Exact("attn_flash_warp"),
            Stem::Exact("attn_flash_warp_bm32"),
        ],
        unit: Some(ComputeUnit::Coopmat),
        allowed: &[ATTN_FLASH],
        narrow: &[],
        router: false,
        orders: &[],
        case: Some("attn_flash"),
        reason: None,
    },
    Row {
        stems: &[
            Stem::Exact("attn_flash_own_bm32_fa"),
            Stem::Exact("attn_flash_own_fa"),
            Stem::Prefix("attn_flash_own_bm16"),
            Stem::Prefix("attn_flash_own_fold"),
            Stem::Prefix("attn_flash_partial_bm32"),
            Stem::Prefix("attn_flash_partial_stage"),
            Stem::Prefix("attn_flash_reg"),
            Stem::Exact("attn_flash_warp_bm32_bda"),
            Stem::Exact("attn_flash_warp_bm32_bda_fa"),
            Stem::Exact("attn_flash_warp_bm32_fa"),
            Stem::Exact("attn_flash"),
            Stem::Exact("attn_flash_bm32"),
            Stem::Exact("attn_flash_cm2"),
            Stem::Exact("attn_flash_partial"),
            Stem::Exact("attn_flash_partial_bda"),
            Stem::Exact("attn_flash_sg"),
            Stem::Exact("attn_flash_sg_fa"),
            Stem::Exact("attn_flash_warp_bda"),
            Stem::Exact("attn_flash_warp_bda_fa"),
            Stem::Exact("attn_flash_warp_fa"),
        ],
        unit: Some(ComputeUnit::Coopmat),
        allowed: &[ATTN_FLASH],
        narrow: &[],
        router: false,
        orders: &[],
        case: None,
        reason: Some("no per-kernel case yet: the other flash builds (the bm16 tile, the bm32 tiles other than `attn_flash_warp_bm32` and `attn_flash_own_bm32`, the GQA fold, the fused, register-O, subgroup-row, cm2, staged, BDA and fresh-accumulator `_fa` builds) (B-S5F-LEFT)"),
    },
    Row {
        stems: &[
            Stem::Prefix("attn_partial_ml_"),
        ],
        unit: Some(ComputeUnit::Fma),
        allowed: ATTN_INLINE,
        narrow: &[],
        router: false,
        orders: &[],
        case: None,
        reason: Some("no per-kernel case yet: the inline-decode builds over Q4/Q5 block caches (B-S5F-LEFT)"),
    },
    Row {
        stems: &[
            Stem::Exact("attn_kv"),
            Stem::Exact("attn_partial"),
        ],
        unit: Some(ComputeUnit::Fma),
        allowed: &[ATTN_F32],
        narrow: &[],
        router: false,
        orders: &[],
        case: Some("attn_decode"),
        reason: None,
    },
    Row {
        stems: &[
            Stem::Exact("attn_partial_mrows_c256"),
            Stem::Exact("attn_partial_mrows_c256_sg16"),
        ],
        unit: Some(ComputeUnit::Fma),
        allowed: &[ATTN_F32],
        narrow: &[],
        router: false,
        orders: &[],
        case: Some("attn_mrows"),
        reason: None,
    },
    Row {
        stems: &[
            Stem::Exact("attn_nc_fa_hd128_g2"),
            Stem::Exact("attn_nc_fa_hd256_g2"),
        ],
        unit: Some(ComputeUnit::Fma),
        allowed: &[ATTN_F32],
        narrow: &[],
        router: false,
        orders: &[],
        case: Some("attn_nc_fa"),
        reason: None,
    },
    Row {
        stems: &[
            Stem::Prefix("attn_decode"),
            Stem::Prefix("attn_dsplit_"),
            Stem::Prefix("attn_ktile_"),
            Stem::Prefix("attn_kv_"),
            Stem::Prefix("attn_nc_fa_hd128_g2_r64"),
            Stem::Prefix("attn_nc_fa_hd128_g4"),
            Stem::Prefix("attn_nc_fa_hd128_pvfull"),
            Stem::Prefix("attn_nc_fa_hd256_g2_r64"),
            Stem::Prefix("attn_nc_fa_hd256_g4"),
            Stem::Prefix("attn_nc_fa_hd256_pvfull"),
            Stem::Prefix("attn_nc_fa_hd512"),
            Stem::Prefix("attn_partial_dyn"),
            Stem::Prefix("attn_partial_dynac"),
            Stem::Prefix("attn_partial_kq8"),
            Stem::Prefix("attn_partial_mrows_c256_bda"),
            Stem::Prefix("attn_partial_mrows_c256_g2"),
            Stem::Prefix("attn_partial_mrows_c256_g4"),
            Stem::Prefix("attn_partial_nohd"),
            Stem::Prefix("attn_partial_q8"),
            Stem::Prefix("attn_partial_vq8"),
            Stem::Exact("attn_nc_fa_hd128"),
            Stem::Exact("attn_nc_fa_hd256"),
            Stem::Exact("attn_partial_bda"),
            Stem::Exact("attn_partial_bda_rx"),
            Stem::Exact("attn_partial_mrows"),
            Stem::Exact("attn_partial_rx"),
        ],
        unit: Some(ComputeUnit::Fma),
        allowed: &[ATTN_F32],
        narrow: &[],
        router: false,
        orders: &[],
        case: None,
        reason: Some("no per-kernel case yet: the replay (_dyn, _dynac), BDA, Q8, the other rows-batched (_bda, _g2, _g4, un-chunked), head-dim-general, sinks, bias and compressed-segment builds, attn_decode, the dsplit and ktile probes, and the other attn_nc_fa builds (B-S5F-LEFT)"),
    },
    Row {
        stems: &[
            Stem::Exact("mla"),
            Stem::Exact("mla_sg"),
        ],
        unit: Some(ComputeUnit::Fma),
        allowed: &[ATTN_F32_Q],
        narrow: &[],
        router: false,
        orders: &[],
        case: Some("attn_mla"),
        reason: None,
    },
    Row {
        stems: &[
            Stem::Exact("attention"),
        ],
        unit: Some(ComputeUnit::Fma),
        allowed: &[ATTN_F32_Q],
        narrow: &[],
        router: false,
        orders: &[],
        case: Some("attn_online"),
        reason: None,
    },
    Row {
        stems: &[
            Stem::Prefix("mla_bias"),
            Stem::Prefix("mla_ff"),
            Stem::Prefix("mla_sg_"),
        ],
        unit: Some(ComputeUnit::Fma),
        allowed: &[ATTN_F32_Q],
        narrow: &[],
        router: false,
        orders: &[],
        case: None,
        reason: Some("no per-kernel case yet: the YaRN frequency-factor (_ff) and key-bias (_bias) latent attention builds (B-S5F-LEFT)"),
    },
    Row {
        stems: &[
            Stem::Prefix("lightning_"),
        ],
        unit: Some(ComputeUnit::Fma),
        allowed: &[],
        narrow: &[],
        router: false,
        orders: &[],
        case: None,
        reason: Some("no per-kernel case yet (B-S5F-LEFT); lightning_indexer is declared neutral at its dispatch although it computes dot-product scores; whether it carries a Precision is open"),
    },
    Row {
        stems: &[
            Stem::Prefix("compress_"),
        ],
        unit: Some(ComputeUnit::Scalar),
        allowed: &[],
        narrow: &[],
        router: false,
        orders: &[],
        case: None,
        reason: Some("no per-kernel case yet: the compressed-segment pooling (B-S5F-LEFT)"),
    },
    Row {
        stems: &[
            Stem::Prefix("dequant_"),
        ],
        unit: Some(ComputeUnit::Scalar),
        allowed: &[],
        narrow: &[Store::F16],
        router: false,
        orders: &[],
        case: None,
        reason: Some("no per-kernel case yet: the KV dequantize prepasses into f16 (B-S5F-LEFT)"),
    },
    Row {
        stems: &[
            Stem::Prefix("quant_kv_"),
            Stem::Prefix("quant_turbo_"),
            Stem::Prefix("store_q8"),
        ],
        unit: Some(ComputeUnit::Scalar),
        allowed: &[],
        narrow: &[Store::Int8],
        router: false,
        orders: &[],
        case: None,
        reason: Some("no per-kernel case yet: the KV quantizers (B-S5F-LEFT)"),
    },
    Row {
        stems: &[
            Stem::Prefix("store_f16"),
        ],
        unit: Some(ComputeUnit::Scalar),
        allowed: &[],
        narrow: &[Store::F16],
        router: false,
        orders: &[],
        case: None,
        reason: Some("no per-kernel case yet: the f16 KV and activation stores (B-S5F-LEFT)"),
    },
    Row {
        stems: &[
            Stem::Prefix("store_kv_bf16"),
        ],
        unit: Some(ComputeUnit::Scalar),
        allowed: &[],
        narrow: &[Store::Bf16],
        router: false,
        orders: &[],
        case: None,
        reason: Some("no per-kernel case yet: the bf16 KV store (B-S5F-LEFT)"),
    },
    Row {
        stems: &[
            Stem::Prefix("store_kv_f32"),
        ],
        unit: None,
        allowed: &[],
        narrow: &[],
        router: false,
        orders: &[],
        case: None,
        reason: Some("no per-kernel case yet: the f32 KV store, a copy (B-S5F-LEFT)"),
    },
    Row {
        stems: &[
            Stem::Exact("gemm_proj"),
            Stem::Exact("gemm_proj_fa"),
        ],
        unit: Some(ComputeUnit::Coopmat),
        allowed: F16_EXACT,
        narrow: &[],
        router: false,
        orders: &[],
        case: Some("float_gemm_coopmat"),
        reason: None,
    },
    Row {
        stems: &[
            Stem::Exact("gemm_proj_warp"),
            Stem::Exact("gemm_proj_warp_fa"),
        ],
        unit: Some(ComputeUnit::Coopmat),
        allowed: F16_EXACT,
        narrow: &[],
        router: false,
        orders: &[],
        case: None,
        reason: pending!("S5d", "no S5d case reaches it"),
    },
    Row {
        stems: &[
            Stem::Prefix("gemm_coopmat_"),
            Stem::Exact("gemm_warp"),
        ],
        unit: Some(ComputeUnit::Coopmat),
        allowed: F16_EXACT,
        narrow: &[],
        router: false,
        orders: &[],
        case: None,
        reason: pending!("S5d", "no recorder dispatch declares these two; the descriptor is read from the shader"),
    },
    Row {
        stems: &[
            Stem::Exact("native_gemm_q2_0"),
            Stem::Exact("native_gemm_pq2_0"),
            Stem::Prefix("native_gemm_warp_q2_0"),
            Stem::Prefix("native_gemm_warp_pq2_0"),
        ],
        unit: Some(ComputeUnit::Coopmat),
        allowed: F16_STAGED,
        narrow: &[],
        router: false,
        orders: &[],
        case: Some("q2_gemm_coopmat"),
        reason: None,
    },
    Row {
        stems: &[
            Stem::Prefix("native_gemm_pq1_"),
            Stem::Prefix("native_gemm_ptq1_"),
            Stem::Prefix("native_gemm_q1_"),
            Stem::Prefix("native_gemm_q4_"),
            Stem::Prefix("native_gemm_q5_"),
            Stem::Prefix("native_gemm_q8_"),
            Stem::Prefix("native_gemm_tq1_"),
            Stem::Prefix("native_gemm_tq2_"),
            Stem::Exact("native_gemm_bf16"),
            Stem::Exact("native_gemm_iq1m"),
            Stem::Exact("native_gemm_iq1s"),
            Stem::Exact("native_gemm_iq2s"),
            Stem::Exact("native_gemm_iq2xs"),
            Stem::Exact("native_gemm_iq2xxs"),
            Stem::Exact("native_gemm_iq3s"),
            Stem::Exact("native_gemm_iq3xxs"),
            Stem::Exact("native_gemm_iq4nl"),
            Stem::Exact("native_gemm_iq4xs"),
            Stem::Exact("native_gemm_mxfp4"),
            Stem::Exact("native_gemm_nvfp4"),
            Stem::Exact("native_gemm_q2k"),
            Stem::Exact("native_gemm_q3k"),
            Stem::Exact("native_gemm_q4k"),
            Stem::Exact("native_gemm_q5k"),
            Stem::Exact("native_gemm_q6k"),
        ],
        unit: Some(ComputeUnit::Coopmat),
        allowed: F16_STAGED,
        narrow: &[],
        router: false,
        orders: &[],
        case: None,
        reason: pending!("S5d"),
    },
    Row {
        stems: &[
            Stem::Prefix("native_gemm_warp_bf16cm"),
        ],
        unit: Some(ComputeUnit::Coopmat),
        allowed: BF16_OPERAND,
        narrow: &[],
        router: false,
        orders: &[],
        case: None,
        reason: pending!("S5d"),
    },
    Row {
        stems: &[Stem::Prefix("native_gemm_warp_f16_")],
        unit: Some(ComputeUnit::Coopmat),
        allowed: F16_EXACT,
        narrow: &[],
        router: false,
        orders: &[],
        case: Some("float_gemm_coopmat"),
        reason: None,
    },
    Row {
        stems: &[
            Stem::Exact("native_gemm_warp_bf16_n128"),
            Stem::Exact("native_gemm_warp_bf16_n128_fa"),
        ],
        unit: Some(ComputeUnit::Coopmat),
        allowed: F16_STAGED,
        narrow: &[],
        router: false,
        orders: &[],
        case: Some("float_gemm_coopmat"),
        reason: None,
    },
    Row {
        stems: &[
            Stem::Prefix("native_gemm_warp_iq4nl"),
            Stem::Prefix("native_gemm_warp_iq4xs"),
            Stem::Prefix("native_gemm_warp_q2k"),
            Stem::Prefix("native_gemm_warp_q3k"),
            Stem::Prefix("native_gemm_warp_q4_"),
            Stem::Prefix("native_gemm_warp_q4k"),
            Stem::Prefix("native_gemm_warp_q5_"),
            Stem::Prefix("native_gemm_warp_q5k"),
            Stem::Prefix("native_gemm_warp_q6k"),
            Stem::Prefix("native_gemm_warp_q8_"),
            Stem::Exact("native_gemm_warp_bf16"),
            Stem::Exact("native_gemm_warp_bf16_fa"),
        ],
        unit: Some(ComputeUnit::Coopmat),
        allowed: F16_STAGED,
        narrow: &[],
        router: false,
        orders: &[],
        case: None,
        reason: pending!("S5d"),
    },
    Row {
        stems: &[
            Stem::Exact("native_gemm_fma_f32"),
        ],
        unit: Some(ComputeUnit::Fma),
        allowed: &[F32_WEIGHT_LINEAR],
        narrow: &[],
        router: false,
        orders: &[],
        case: Some("float_gemm_fma"),
        reason: None,
    },
    Row {
        stems: &[
            Stem::Exact("native_gemm_fma_f16"),
            Stem::Exact("native_gemm_fma_bf16"),
        ],
        unit: Some(ComputeUnit::Fma),
        allowed: &[F32_LINEAR],
        narrow: &[],
        router: false,
        orders: &[],
        case: Some("float_gemm_fma"),
        reason: None,
    },
    Row {
        stems: &[
            Stem::Prefix("native_gemm_kq_"),
        ],
        unit: Some(ComputeUnit::Fma),
        allowed: &[F32_LINEAR],
        narrow: &[],
        router: false,
        orders: &[],
        case: Some("kq_fma_gemm"),
        reason: None,
    },
    Row {
        stems: &[
            Stem::Prefix("matmul_"),
        ],
        unit: Some(ComputeUnit::Fma),
        allowed: &[F32_WEIGHT_LINEAR],
        narrow: &[],
        router: false,
        orders: &[],
        case: None,
        reason: pending!("S5d", "dispatched by Backend::matmul_f32, outside the recorder, so no dispatch tag declares it; the descriptor is read from the shader"),
    },
    // Named under `kq_fma_gemm` (each row carries one case id); `float_gemm_coopmat`
    // (`native_gemm_warp_f16_sk`) and `exl3_mmv` also dispatch `splitk_reduce`.
    Row {
        stems: &[
            Stem::Exact("splitk_reduce"),
        ],
        unit: None,
        allowed: &[],
        narrow: &[],
        router: false,
        orders: &[],
        case: Some("kq_fma_gemm"),
        reason: None,
    },
    Row {
        stems: &[
            Stem::Prefix("native_f16_coopvec"),
            Stem::Exact("native_idm_f16_coopvec"),
        ],
        unit: Some(ComputeUnit::CoopVec),
        allowed: F16_EXACT,
        narrow: &[],
        router: false,
        orders: &[],
        case: None,
        reason: pending!("S5d"),
    },
    Row {
        stems: &[
            Stem::Prefix("native_bf16_dot"),
            Stem::Exact("native_mrow_bf16_dot"),
        ],
        unit: Some(ComputeUnit::Bf16Dot),
        allowed: BF16_OPERAND,
        narrow: &[],
        router: false,
        orders: &[],
        case: None,
        reason: pending!("S5d", "the unit is read from the shader source (a bf16vec dot), not from a scan"),
    },
    Row {
        stems: &[
            Stem::Exact("linear_f32r_mrow4_v4"),
            Stem::Exact("linear_f32r_mrow8_v4"),
            Stem::Exact("linear_f32r_v4"),
            Stem::Exact("linear_f32_mo"),
        ],
        unit: Some(ComputeUnit::Fma),
        allowed: &[F32_WEIGHT_LINEAR],
        narrow: &[],
        router: true,
        orders: &[],
        case: Some("float_gemv"),
        reason: None,
    },
    Row {
        stems: &[
            Stem::Exact("linear_f32r"),
            Stem::Exact("linear_f32r_mrow8"),
        ],
        unit: Some(ComputeUnit::Fma),
        allowed: &[F32_WEIGHT_LINEAR],
        narrow: &[],
        router: true,
        orders: &[],
        case: None,
        reason: pending!("S5d", "the non-vec4 f32 GEMV builds (unaligned or non-multiple-of-4 in_f, or INFR_NO_F32_V4), no S5d case reaches them"),
    },
    Row {
        stems: &[
            Stem::Exact("native_f16"),
            Stem::Exact("native_f16_res"),
            Stem::Exact("native_f16_rm2"),
            Stem::Exact("native_f16_rm2_res"),
            Stem::Exact("native_f16_rm4"),
            Stem::Exact("native_f16_rm4_res"),
            Stem::Exact("native_mrow_f16"),
            Stem::Exact("native_mrow_f16_rm2"),
            Stem::Exact("native_mrow_f16_rm4"),
        ],
        unit: Some(ComputeUnit::Fma),
        allowed: &[F32_LINEAR],
        narrow: &[],
        router: false,
        orders: &[],
        case: Some("f16_gemv"),
        reason: None,
    },
    Row {
        stems: &[
            Stem::Exact("linear_f16"),
            Stem::Exact("linear_bf16"),
            Stem::Exact("native_bf16"),
            Stem::Exact("native_mrow_bf16"),
        ],
        unit: Some(ComputeUnit::Fma),
        allowed: &[F32_LINEAR],
        narrow: &[],
        router: false,
        orders: &[],
        case: Some("float_gemv"),
        reason: None,
    },
    Row {
        stems: &[
            Stem::Exact("linear_f16_noext"),
            Stem::Exact("linear_res"),
            Stem::Prefix("native_bf16_sgrot"),
            Stem::Prefix("native_gemv_"),
            Stem::Prefix("native_id_"),
            Stem::Prefix("native_idm_bf16"),
            Stem::Prefix("native_idm_f32"),
            Stem::Prefix("native_idm_iq1m"),
            Stem::Prefix("native_idm_iq1s"),
            Stem::Prefix("native_idm_iq2s"),
            Stem::Prefix("native_idm_iq2xs"),
            Stem::Prefix("native_idm_iq2xxs"),
            Stem::Prefix("native_idm_iq3s"),
            Stem::Prefix("native_idm_iq3xxs"),
            Stem::Prefix("native_idm_iq4nl"),
            Stem::Prefix("native_idm_iq4xs"),
            Stem::Prefix("native_idm_mxfp4"),
            Stem::Prefix("native_idm_nvfp4"),
            Stem::Prefix("native_idm_pq1_"),
            Stem::Prefix("native_idm_pq2_"),
            Stem::Prefix("native_idm_ptq1_"),
            Stem::Prefix("native_idm_q1_"),
            Stem::Prefix("native_idm_q2_"),
            Stem::Prefix("native_idm_q2k"),
            Stem::Prefix("native_idm_q3k"),
            Stem::Prefix("native_idm_q4_"),
            Stem::Prefix("native_idm_q4k"),
            Stem::Prefix("native_idm_q5_"),
            Stem::Prefix("native_idm_q5k"),
            Stem::Prefix("native_idm_q6k"),
            Stem::Prefix("native_idm_q8_"),
            Stem::Prefix("native_idm_tq1_"),
            Stem::Prefix("native_idm_tq2_"),
            Stem::Prefix("native_iq1m"),
            Stem::Prefix("native_iq1s"),
            Stem::Prefix("native_iq2s"),
            Stem::Prefix("native_iq2xs"),
            Stem::Prefix("native_iq2xxs"),
            Stem::Prefix("native_iq3s"),
            Stem::Prefix("native_iq3xxs"),
            Stem::Prefix("native_iq4nl"),
            Stem::Prefix("native_iq4xs"),
            Stem::Prefix("native_mrow_pq2_"),
            Stem::Prefix("native_mrow_q2_"),
            Stem::Prefix("native_mrow_q4_"),
            Stem::Prefix("native_mrow_q5_"),
            Stem::Prefix("native_mrow_q8_"),
            Stem::Prefix("native_mxfp4"),
            Stem::Prefix("native_nvfp4"),
            Stem::Prefix("native_pq1_"),
            Stem::Prefix("native_pq2_"),
            Stem::Prefix("native_ptq1_"),
            Stem::Prefix("native_q1_"),
            Stem::Prefix("native_q2_"),
            Stem::Prefix("native_q2k"),
            Stem::Prefix("native_q3k"),
            Stem::Prefix("native_q4_"),
            Stem::Prefix("native_q4k"),
            Stem::Prefix("native_q5_"),
            Stem::Prefix("native_q5k"),
            Stem::Exact("native_q6k"),
            Stem::Exact("native_q6k_res"),
            Stem::Exact("native_q6k_rm2"),
            Stem::Exact("native_q6k_rm2_res"),
            Stem::Exact("native_q6k_rm2_sg"),
            Stem::Exact("native_q6k_rm2_sg_res"),
            Stem::Exact("native_q6k_rm4"),
            Stem::Exact("native_q6k_rm4_res"),
            Stem::Prefix("native_q8_"),
            Stem::Prefix("native_tq1_"),
            Stem::Prefix("native_tq2_"),
            Stem::Exact("native_bf16_res"),
            Stem::Exact("native_idm_f16"),
            Stem::Exact("native_idm_f16_paged"),
            Stem::Exact("native_mrow_bf16_sgrot"),
            Stem::Exact("native_mrow_iq4nl"),
            Stem::Exact("native_mrow_iq4xs"),
            Stem::Exact("native_mrow_q2k"),
            Stem::Exact("native_mrow_q3k"),
            Stem::Exact("native_mrow_q4k"),
            Stem::Exact("native_mrow_q5k"),
            Stem::Exact("native_mrow_q6k"),
        ],
        unit: Some(ComputeUnit::Fma),
        allowed: &[F32_LINEAR],
        narrow: &[],
        router: false,
        orders: &[],
        case: None,
        reason: pending!("S5d", "the dequantizing GEMVs over quantized weights, and the float GEMV variants no S5d case reaches (a tuning knob or a device capability selects them), have no case"),
    },
    Row {
        stems: &[
            Stem::Exact("native_q6k_sg"),
            Stem::Exact("native_q6k_sg_res"),
        ],
        unit: Some(ComputeUnit::Fma),
        allowed: &[F32_LINEAR],
        narrow: &[],
        router: false,
        orders: &[],
        case: Some("sg_gemv"),
        reason: None,
    },
    Row {
        stems: &[
            Stem::Prefix("e2b_"),
        ],
        unit: Some(ComputeUnit::Fma),
        allowed: &[F32_WEIGHT_LINEAR],
        narrow: &[],
        router: false,
        orders: &[],
        case: None,
        reason: pending!("S5d"),
    },
    Row {
        stems: &[
            Stem::Exact("native_gemm_dp4a_q4k"),
            Stem::Exact("native_gemm_dp4a_q6k"),
        ],
        unit: Some(ComputeUnit::Dp4a),
        allowed: &[int8(Q8_PLAIN)],
        narrow: &[],
        router: false,
        orders: &[],
        case: Some("int8_dp4a"),
        reason: None,
    },
    Row {
        stems: &[
            Stem::Prefix("native_gemm_dp4a_q4k_"),
            Stem::Prefix("native_gemm_dp4a_q5k"),
            Stem::Prefix("native_gemm_dp4a_q6k_"),
        ],
        unit: Some(ComputeUnit::Dp4a),
        allowed: &[int8(Q8_PLAIN), int8(Q8_TWO_CODE)],
        narrow: &[],
        router: false,
        orders: &[],
        case: None,
        reason: Some("no per-kernel case yet: Q5_K and the two-code (_lo) builds (B-S5E-LEFT)"),
    },
    // Every format with a dense `mmq` build and no two-code (`_lo`) one (Q4_0, Q2_K, Q3_K, the IQ
    // formats, MXFP4, NVFP4, and Q2_0 off the wide tile) runs its plain GEMM once per code under
    // `gemm.mmq_lo` (the adapter's two-pass arm), declaring the two-code quantizer it reads. Q4_0's
    // row has a case, which holds the plain quantizer (B-S5E-LEFT); the other row below allows
    // both.
    Row {
        stems: &[
            Stem::Exact("native_gemm_mmq_q4_0"),
        ],
        unit: Some(ComputeUnit::Dp4a),
        allowed: &[int8(Q8_PLAIN), int8(Q8_TWO_CODE)],
        narrow: &[],
        router: false,
        orders: &[],
        case: Some("int8_mmq"),
        reason: None,
    },
    Row {
        stems: &[
            Stem::Exact("native_gemm_mmq_q4k_streamed"),
            Stem::Exact("native_gemm_mmq_q6k_streamed"),
            Stem::Exact("native_gemm_mmq_q8_0"),
        ],
        unit: Some(ComputeUnit::Dp4a),
        allowed: &[int8(Q8_PLAIN)],
        narrow: &[],
        router: false,
        orders: &[],
        case: Some("int8_mmq"),
        reason: None,
    },
    Row {
        stems: &[
            Stem::Prefix("native_gemm_mmq_iq"),
            Stem::Prefix("native_gemm_mmq_mxfp4"),
            Stem::Prefix("native_gemm_mmq_nvfp4"),
            Stem::Prefix("native_gemm_mmq_pq2_"),
            Stem::Prefix("native_gemm_mmq_q2"),
            Stem::Prefix("native_gemm_mmq_q3"),
            Stem::Prefix("native_gemm_mmq_q4_0_xpg"),
            Stem::Prefix("native_gemm_mmq_q4_1"),
            Stem::Prefix("native_gemm_mmq_q4k_lo"),
            Stem::Prefix("native_gemm_mmq_q4k_xpg"),
            Stem::Prefix("native_gemm_mmq_q5"),
            Stem::Prefix("native_gemm_mmq_q6k_lo"),
            Stem::Prefix("native_gemm_mmq_q6k_xpg"),
            Stem::Prefix("native_gemm_mmq_q8_0_xpg"),
            Stem::Exact("native_gemm_mmq_q8_0_lo"),
            Stem::Prefix("native_gemm_mmq_wide"),
            Stem::Exact("native_gemm_mmq_q4k"),
            Stem::Exact("native_gemm_mmq_q6k"),
        ],
        unit: Some(ComputeUnit::Dp4a),
        allowed: &[int8(Q8_PLAIN), int8(Q8_TWO_CODE)],
        narrow: &[],
        router: false,
        orders: &[],
        case: None,
        reason: Some("no per-kernel case yet: the other formats, the paged expert (_xpg) builds and the two-code (_lo), wide and bound-weight builds (B-S5E-LEFT, B-S5H-LEFT); the allowed set is the union over the family: the two-code (_lo) builds are not split out yet"),
    },
    Row {
        stems: &[
            Stem::Exact("native_gemm_mmq_q4_0_xp"),
            Stem::Exact("native_gemm_mmq_q4_0_xp32"),
            Stem::Exact("native_gemm_mmq_q4k_xp"),
            Stem::Exact("native_gemm_mmq_q4k_xp128"),
            Stem::Exact("native_gemm_mmq_q4k_xp32"),
            Stem::Exact("native_gemm_mmq_q4k_xp32w"),
            Stem::Exact("native_gemm_mmq_q6k_xp"),
            Stem::Exact("native_gemm_mmq_q6k_xp128"),
            Stem::Exact("native_gemm_mmq_q6k_xp32"),
            Stem::Exact("native_gemm_mmq_q6k_xp32w"),
            Stem::Exact("native_gemm_mmq_q8_0_xp"),
            Stem::Exact("native_gemm_mmq_q8_0_xp32"),
        ],
        unit: Some(ComputeUnit::Dp4a),
        allowed: &[int8(Q8_PLAIN)],
        narrow: &[],
        router: false,
        orders: &[],
        case: Some("moe_mmq"),
        reason: None,
    },
    Row {
        stems: &[
            Stem::Exact("native_gemm_mmq_q4k_xp128_hi"),
            Stem::Exact("native_gemm_mmq_q4k_xp32_hi"),
            Stem::Exact("native_gemm_mmq_q4k_xp32w_hi"),
            Stem::Exact("native_gemm_mmq_q4k_xp_hi"),
            Stem::Exact("native_gemm_mmq_q6k_xp128_hi"),
            Stem::Exact("native_gemm_mmq_q6k_xp32_hi"),
            Stem::Exact("native_gemm_mmq_q6k_xp32w_hi"),
            Stem::Exact("native_gemm_mmq_q6k_xp_hi"),
        ],
        unit: Some(ComputeUnit::Dp4a),
        allowed: &[int8(Q8_OUTLIER)],
        narrow: &[],
        router: false,
        orders: &[],
        case: Some("moe_mmq"),
        reason: None,
    },
    Row {
        stems: &[
            Stem::Prefix("native_gemm_i8cm_q8_0_rowscale"),
        ],
        unit: Some(ComputeUnit::Int8Coopmat),
        allowed: &[int8(Q8_ROW)],
        narrow: &[],
        router: false,
        orders: &[],
        case: None,
        reason: Some("no per-kernel case yet: the whole-row activation scale build of the Q8_0 int8 coopmat GEMM; covering it takes a case through the row-scale quantizer (B-S5E-LEFT)"),
    },
    Row {
        stems: &[
            Stem::Exact("native_gemm_i8cm_q4_0_l"),
            Stem::Exact("native_gemm_i8cm_q4_0_m"),
            Stem::Exact("native_gemm_i8cm_q4k_l"),
            Stem::Exact("native_gemm_i8cm_q4k_m"),
            Stem::Exact("native_gemm_i8cm_q6k_l"),
            Stem::Exact("native_gemm_i8cm_q6k_m"),
            Stem::Exact("native_gemm_i8cm_q8_0_l"),
            Stem::Exact("native_gemm_i8cm_q8_0_m"),
        ],
        unit: Some(ComputeUnit::Int8Coopmat),
        allowed: &[int8(Q8_PLAIN)],
        narrow: &[],
        router: false,
        orders: &[],
        case: Some("int8_i8cm"),
        reason: None,
    },
    Row {
        stems: &[
            Stem::Prefix("native_gemm_i8cm_iq4_"),
            Stem::Prefix("native_gemm_i8cm_pq2_"),
            Stem::Prefix("native_gemm_i8cm_q2_"),
            Stem::Prefix("native_gemm_i8cm_q2k_"),
            Stem::Prefix("native_gemm_i8cm_q3k_"),
            Stem::Prefix("native_gemm_i8cm_q4_1_"),
            Stem::Prefix("native_gemm_i8cm_q5k_"),
            Stem::Prefix("native_gemm_i8cm_q8_0_gfx12"),
            Stem::Exact("native_gemm_i8cm_q4_0_l_gfx12"),
            Stem::Exact("native_gemm_i8cm_q4_0_m_gfx12"),
            Stem::Exact("native_gemm_i8cm_q4k_l_gfx12"),
            Stem::Exact("native_gemm_i8cm_q4k_m_gfx12"),
            Stem::Exact("native_gemm_i8cm_q6k_l_gfx12"),
            Stem::Exact("native_gemm_i8cm_q6k_m_gfx12"),
            Stem::Exact("native_gemm_i8cm_q8_0"),
            Stem::Exact("native_gemm_i8cm_q8_0_l_gfx12"),
            Stem::Exact("native_gemm_i8cm_q8_0_m_gfx12"),
            Stem::Exact("native_gemm_i8cm_q8_0_streamed"),
        ],
        unit: Some(ComputeUnit::Int8Coopmat),
        allowed: &[int8(Q8_PLAIN)],
        narrow: &[],
        router: false,
        orders: &[],
        case: None,
        reason: Some("no per-kernel case yet: the other formats, the RDNA4 (_gfx12) builds and the Q8_0 measurement kernel (B-S5E-LEFT)"),
    },
    Row {
        stems: &[
            Stem::Prefix("native_mmv_mrow_q4k_m4_res_"),
            Stem::Prefix("native_mmv_mrow_q6k_m4_res_"),
            Stem::Prefix("native_mmv_mrow_q6k_o4_m4_res_"),
            Stem::Exact("native_mmv_mrow_q4k_m4_fuseq"),
            Stem::Exact("native_mmv_mrow_q4k_o4_m4_fuseq"),
            Stem::Exact("native_mmv_mrow_q4k_o4_m4_res_fuseq"),
            Stem::Exact("native_mmv_mrow_q6k_m4_fuseq"),
            Stem::Exact("native_mmv_mrow_q6k_o4_m4_fuseq"),
        ],
        unit: Some(ComputeUnit::Dp4a),
        allowed: &[INT8_FUSED],
        narrow: &[],
        router: false,
        orders: &[],
        case: None,
        reason: Some("no per-kernel case yet: the residual-add (_res) and fused-quantizer (_fuseq) GEMV builds; covering them takes the residual add and the fused quantizer's rounding in the reference (B-S5E-LEFT)"),
    },
    Row {
        stems: &[
            Stem::Exact("native_mmv_mrow_q4_0"),
            Stem::Exact("native_mmv_mrow_q4_0_m4"),
            Stem::Exact("native_mmv_mrow_q4_0_o4"),
            Stem::Exact("native_mmv_mrow_q4_0_o4_m4"),
            Stem::Exact("native_mmv_mrow_q4k"),
            Stem::Exact("native_mmv_mrow_q4k_m4"),
            Stem::Exact("native_mmv_mrow_q4k_o4_m4_packed_meta"),
            Stem::Exact("native_mmv_mrow_q4k_o4_packed_meta"),
            Stem::Exact("native_mmv_mrow_q6k"),
            Stem::Exact("native_mmv_mrow_q6k_m4"),
            Stem::Exact("native_mmv_mrow_q6k_o4"),
            Stem::Exact("native_mmv_mrow_q6k_o4_m4"),
            Stem::Exact("native_mmv_mrow_q8_0"),
            Stem::Exact("native_mmv_mrow_q8_0_m4"),
            Stem::Exact("native_mmv_mrow_q8_0_o4"),
            Stem::Exact("native_mmv_mrow_q8_0_o4_m4"),
        ],
        unit: Some(ComputeUnit::Dp4a),
        allowed: &[int8(Q8_PLAIN)],
        narrow: &[],
        router: false,
        orders: &[
            (
                int8_lanes(16, Term::ScaledThenMinusMin),
                &[
                    "native_mmv_mrow_q4_0_o4",
                    "native_mmv_mrow_q4_0_o4_m4",
                    "native_mmv_mrow_q4k_o4_m4_packed_meta",
                    "native_mmv_mrow_q4k_o4_packed_meta",
                    "native_mmv_mrow_q8_0_o4",
                    "native_mmv_mrow_q8_0_o4_m4",
                ],
            ),
            (
                int8_lanes(64, Term::ScaledThenMinusMin),
                &[
                    "native_mmv_mrow_q4_0",
                    "native_mmv_mrow_q4_0_m4",
                    "native_mmv_mrow_q4k",
                    "native_mmv_mrow_q4k_m4",
                    "native_mmv_mrow_q8_0",
                    "native_mmv_mrow_q8_0_m4",
                ],
            ),
            (
                int8_lanes(16, Term::HalvesThenScale),
                &[
                    "native_mmv_mrow_q6k_o4",
                    "native_mmv_mrow_q6k_o4_m4",
                ],
            ),
            (
                int8_lanes(64, Term::HalvesThenScale),
                &[
                    "native_mmv_mrow_q6k",
                    "native_mmv_mrow_q6k_m4",
                ],
            ),
        ],
        case: Some("int8_mmv"),
        reason: None,
    },
    Row {
        stems: &[
            Stem::Prefix("exp_native_gemv_kq_warp_i8_"),
            Stem::Prefix("exp_native_gemv_kq_warp_mrow_i8_"),
        ],
        unit: Some(ComputeUnit::Dp4a),
        allowed: &[int8(Q8_PLAIN)],
        narrow: &[],
        router: false,
        orders: &[],
        case: None,
        reason: Some(
            "no per-kernel harness case yet: the 1-warp K-quant GEMVs on int8 activations are \
             held by the kq_warp_i8_gemv_and_mrow_parity host-reference test (B-S5E-LEFT)",
        ),
    },
    Row {
        stems: &[
            Stem::Prefix("native_mmv_id_"),
            Stem::Prefix("native_mmv_iq4xs"),
            Stem::Prefix("native_mmv_mrow_iq4nl"),
            Stem::Prefix("native_mmv_mrow_iq4xs"),
            Stem::Prefix("native_mmv_mrow_pq2_"),
            Stem::Prefix("native_mmv_mrow_q2_"),
            Stem::Prefix("native_mmv_mrow_q2k"),
            Stem::Prefix("native_mmv_mrow_q3k"),
            Stem::Prefix("native_mmv_mrow_q4_1"),
            Stem::Prefix("native_mmv_mrow_q4k_o4_m4_res_packed_"),
            Stem::Prefix("native_mmv_mrow_q5_"),
            Stem::Prefix("native_mmv_mrow_q5k"),
            Stem::Prefix("native_mmv_mw_"),
            Stem::Prefix("native_mmv_pq2_"),
            Stem::Prefix("native_mmv_q2_"),
            Stem::Prefix("native_mmv_q4k"),
            Stem::Prefix("native_mmv_q6k"),
            Stem::Exact("native_mmv_mrow_q4_0_m16"),
            Stem::Exact("native_mmv_mrow_q4_0_m4_res"),
            Stem::Exact("native_mmv_mrow_q4_0_o4_m4_res"),
            Stem::Exact("native_mmv_mrow_q4k_m16"),
            Stem::Exact("native_mmv_mrow_q4k_m4_res"),
            Stem::Exact("native_mmv_mrow_q4k_o4"),
            Stem::Exact("native_mmv_mrow_q4k_o4_m4"),
            Stem::Exact("native_mmv_mrow_q4k_o4_m4_res"),
            Stem::Exact("native_mmv_mrow_q6k_m16"),
            Stem::Exact("native_mmv_mrow_q6k_m4_res"),
            Stem::Exact("native_mmv_mrow_q6k_o4_m4_res"),
            Stem::Exact("native_mmv_mrow_q8_0_m16"),
            Stem::Exact("native_mmv_mrow_q8_0_m4_res"),
            Stem::Exact("native_mmv_mrow_q8_0_o4_m4_res"),
        ],
        unit: Some(ComputeUnit::Dp4a),
        allowed: &[int8(Q8_PLAIN)],
        narrow: &[],
        router: false,
        orders: &[
            (
                int8_lanes(16, Term::ScaledThenMinusMin),
                &[
                    "native_mmv_mrow_pq2_0_o4",
                    "native_mmv_mrow_pq2_0_o4_m4",
                    "native_mmv_mrow_pq2_0_o4_m4_res",
                    "native_mmv_mrow_q2_0_o4",
                    "native_mmv_mrow_q2_0_o4_m4",
                    "native_mmv_mrow_q2_0_o4_m4_res",
                    "native_mmv_mrow_q4_0_o4_m4_res",
                    "native_mmv_mrow_q4k_o4",
                    "native_mmv_mrow_q4k_o4_m4",
                    "native_mmv_mrow_q4k_o4_m4_res",
                    "native_mmv_mrow_q4k_o4_m4_res_packed_meta",
                    "native_mmv_mrow_q5_0_o4",
                    "native_mmv_mrow_q5_0_o4_m4",
                    "native_mmv_mrow_q5_0_o4_m4_res",
                    "native_mmv_mrow_q8_0_o4_m4_res",
                ],
            ),
            (
                int8_lanes(64, Term::ScaledThenMinusMin),
                &[
                    "native_mmv_mrow_pq2_0",
                    "native_mmv_mrow_pq2_0_m16",
                    "native_mmv_mrow_pq2_0_m4",
                    "native_mmv_mrow_pq2_0_m4_res",
                    "native_mmv_mrow_q2_0",
                    "native_mmv_mrow_q2_0_m16",
                    "native_mmv_mrow_q2_0_m4",
                    "native_mmv_mrow_q2_0_m4_res",
                    "native_mmv_mrow_q4_0_m16",
                    "native_mmv_mrow_q4_0_m4_res",
                    "native_mmv_mrow_q4k_m16",
                    "native_mmv_mrow_q4k_m4_res",
                    "native_mmv_mrow_q5_0",
                    "native_mmv_mrow_q5_0_m16",
                    "native_mmv_mrow_q5_0_m4",
                    "native_mmv_mrow_q5_0_m4_res",
                    "native_mmv_mrow_q8_0_m16",
                    "native_mmv_mrow_q8_0_m4_res",
                ],
            ),
            (
                int8_lanes(16, Term::HalvesThenScale),
                &[
                    "native_mmv_mrow_q6k_o4_m4_res",
                ],
            ),
            (
                int8_lanes(64, Term::HalvesThenScale),
                &[
                    "native_mmv_mrow_q6k_m16",
                    "native_mmv_mrow_q6k_m4_res",
                ],
            ),
        ],
        case: None,
        reason: Some("no per-kernel case yet: the other formats, the 16-row, residual and non-packed Q4_K builds, the expert GEMVs, and the mmv_mw and native_mmv kernels (B-S5E-LEFT). The Q2_0, PQ2_0, Q4_0, Q5_0, Q8_0, Q4_K and Q6_K native_mmv_mrow builds here state their orders (a residual build adds the residual by one f32 add after the reduced sum) and int8_mmv_reproduces_its_order_bit_for_bit holds them; the expert, mmv_mw, native_mmv and other-format kernels state none"),
    },
    Row {
        stems: &[
            Stem::Prefix("native_gemm_f8cm_"),
        ],
        unit: Some(ComputeUnit::Fp8Coopmat),
        allowed: &[FP8],
        narrow: &[],
        router: false,
        orders: &[],
        case: None,
        reason: Some("no per-kernel case yet: the fp8 (E4M3) coopmat GEMM, opt-in on RDNA4; covering it takes an fp8 emulation and an RDNA4 device (B-S5E-LEFT)"),
    },
    Row {
        stems: &[
            Stem::Exact("quant_q8"),
            Stem::Exact("quant_q8_gather"),
            Stem::Exact("quant_q8_gather_hi"),
            Stem::Exact("quant_q8_hi"),
        ],
        unit: Some(ComputeUnit::Scalar),
        allowed: &[],
        narrow: &[Store::Int8, Store::F16],
        router: false,
        orders: &[],
        case: Some("moe_quant"),
        reason: None,
    },
    Row {
        stems: &[
            Stem::Exact("quant_q8_lo"),
            Stem::Prefix("quant_q8_row"),
        ],
        unit: Some(ComputeUnit::Scalar),
        allowed: &[],
        narrow: &[Store::Int8, Store::F16],
        router: false,
        orders: &[],
        case: None,
        reason: Some("no per-kernel case yet: the two-code and row-scale int8 activation quantizers; their own tests (quant_q8_*) hold them to the host (B-S5E-LEFT)"),
    },
    Row {
        stems: &[
            Stem::Prefix("quant_f8_"),
            Stem::Prefix("repack_"),
        ],
        unit: Some(ComputeUnit::Scalar),
        allowed: &[],
        narrow: &[Store::Fp8],
        router: false,
        orders: &[],
        case: None,
        reason: Some("no per-kernel case yet: the fp8 row quantizer and the Q8_0-to-E4M3 weight repack of the fp8 coopmat GEMM; covering them takes an fp8 emulation and an RDNA4 device (B-S5E-LEFT)"),
    },
    Row {
        stems: &[
            Stem::Exact("rmsnorm_f16"),
        ],
        unit: Some(ComputeUnit::Scalar),
        allowed: &[],
        narrow: &[Store::F16],
        router: false,
        orders: &[],
        case: Some("norm"),
        reason: None,
    },
    Row {
        stems: &[
            Stem::Exact("layernorm"),
            Stem::Exact("rmsnorm"),
            Stem::Exact("rmsnorm_add"),
            Stem::Exact("rmsnorm_gate"),
            Stem::Exact("rmsnorm_nw"),
            Stem::Exact("rmsnorm_wide"),
        ],
        unit: Some(ComputeUnit::Scalar),
        allowed: &[],
        narrow: &[],
        router: false,
        orders: &[],
        case: Some("norm"),
        reason: None,
    },
    Row {
        stems: &[
            Stem::Exact("gelu_mul"),
            Stem::Exact("gelu_mul_fused"),
            Stem::Exact("mul_sigmoid"),
            Stem::Exact("silu_mul"),
            Stem::Exact("silu_mul_fused"),
        ],
        unit: Some(ComputeUnit::Scalar),
        allowed: &[],
        narrow: &[],
        router: false,
        orders: &[],
        case: Some("activation"),
        reason: None,
    },
    Row {
        stems: &[
            Stem::Exact("softcap"),
        ],
        unit: Some(ComputeUnit::Scalar),
        allowed: &[],
        narrow: &[],
        router: false,
        orders: &[],
        case: Some("softcap"),
        reason: None,
    },
    Row {
        stems: &[
            Stem::Exact("softmax"),
            Stem::Exact("softmax_dyn"),
        ],
        unit: Some(ComputeUnit::Scalar),
        allowed: &[],
        narrow: &[],
        router: false,
        orders: &[],
        case: Some("softmax"),
        reason: None,
    },
    Row {
        stems: &[
            Stem::Exact("add"),
            Stem::Exact("add_bias"),
            Stem::Exact("mul_vec"),
            Stem::Exact("scale"),
        ],
        unit: Some(ComputeUnit::Scalar),
        allowed: &[],
        narrow: &[],
        router: false,
        orders: &[],
        case: Some("plumbing"),
        reason: None,
    },
    Row {
        stems: &[
            Stem::Exact("add_scaled"),
            Stem::Exact("add_scaled_id"),
            Stem::Prefix("head_"),
        ],
        unit: Some(ComputeUnit::Scalar),
        allowed: &[],
        narrow: &[],
        router: false,
        orders: &[],
        case: None,
        reason: Some("no per-kernel case yet: the scaled adds and the head gate (B-S5G-LEFT, B-S5H-LEFT)"),
    },
    Row {
        stems: &[
            Stem::Exact("hadamard"),
            Stem::Exact("hadamard_s128"),
        ],
        unit: Some(ComputeUnit::Scalar),
        allowed: &[],
        narrow: &[],
        router: false,
        orders: &[],
        case: Some("hadamard"),
        reason: None,
    },
    Row {
        stems: &[
            Stem::Exact("exl3_reduce_had"),
        ],
        unit: Some(ComputeUnit::Scalar),
        allowed: &[],
        narrow: &[],
        router: false,
        orders: &[],
        case: Some("exl3_reduce_had"),
        reason: None,
    },
    Row {
        stems: &[
            Stem::Prefix("qk_"),
        ],
        unit: Some(ComputeUnit::Scalar),
        allowed: &[],
        narrow: &[Store::F16],
        router: false,
        orders: &[],
        case: None,
        reason: Some("no per-kernel case yet: the fused per-head norm and rope, whose parts the norm and rope cases hold (B-S5G-LEFT)"),
    },
    Row {
        stems: &[
            Stem::Exact("rope_f16"),
            Stem::Exact("rope_f16_ff"),
        ],
        unit: Some(ComputeUnit::Scalar),
        allowed: &[],
        narrow: &[Store::F16],
        router: false,
        orders: &[],
        case: Some("rope"),
        reason: None,
    },
    Row {
        stems: &[
            Stem::Exact("rope_f16_bda"),
            Stem::Exact("rope_f16_ff_bda"),
            Stem::Prefix("rope_f16_dyn"),
        ],
        unit: Some(ComputeUnit::Scalar),
        allowed: &[],
        narrow: &[Store::F16],
        router: false,
        orders: &[],
        case: None,
        reason: Some("no per-kernel case yet: the record-once and device-address builds of the f16 rope, the same rotation as rope_f16 (B-S5G-LEFT)"),
    },
    Row {
        stems: &[
            Stem::Prefix("rope_ff"),
            Stem::Exact("rope"),
            Stem::Exact("rope_back"),
            Stem::Exact("rope_neox"),
        ],
        unit: Some(ComputeUnit::Scalar),
        allowed: &[],
        narrow: &[],
        router: false,
        orders: &[],
        case: Some("rope"),
        reason: None,
    },
    Row {
        stems: &[
            Stem::Prefix("rope_angle_"),
        ],
        unit: Some(ComputeUnit::Scalar),
        allowed: &[],
        narrow: &[],
        router: false,
        orders: &[],
        case: None,
        reason: Some("a test-only kernel that drives rope_angle.glsl for ops::tests::rope_angle_matches_f64, which holds its sine and cosine to f64 and its divide bit for bit"),
    },
    Row {
        stems: &[
            Stem::Exact("argmax"),
            Stem::Exact("argmax_part"),
        ],
        unit: Some(ComputeUnit::Scalar),
        allowed: &[],
        narrow: &[],
        router: false,
        orders: &[],
        case: Some("argmax"),
        reason: None,
    },
    Row {
        stems: &[
            Stem::Exact("embed_gather_bf16"),
            Stem::Exact("embed_gather_f16"),
        ],
        unit: Some(ComputeUnit::Scalar),
        allowed: &[],
        narrow: &[],
        router: false,
        orders: &[],
        case: Some("plumbing"),
        reason: None,
    },
    Row {
        stems: &[
            Stem::Prefix("argmax_prob"),
            Stem::Prefix("dg_"),
            Stem::Exact("embed_gather_iq4nl"),
            Stem::Exact("embed_gather_iq4xs"),
            Stem::Exact("embed_gather_pq1_0"),
            Stem::Exact("embed_gather_pq2_0"),
            Stem::Exact("embed_gather_ptq1_0"),
            Stem::Exact("embed_gather_q1_0"),
            Stem::Exact("embed_gather_q2_0"),
            Stem::Exact("embed_gather_q2k"),
            Stem::Exact("embed_gather_q3k"),
            Stem::Exact("embed_gather_q4_0"),
            Stem::Exact("embed_gather_q4_1"),
            Stem::Exact("embed_gather_q4k"),
            Stem::Exact("embed_gather_q5_0"),
            Stem::Exact("embed_gather_q5_1"),
            Stem::Exact("embed_gather_q5k"),
            Stem::Exact("embed_gather_q6k"),
            Stem::Exact("embed_gather_q8_0"),
            Stem::Prefix("sample_"),
            Stem::Prefix("topk_"),
        ],
        unit: Some(ComputeUnit::Scalar),
        allowed: &[],
        narrow: &[],
        router: false,
        orders: &[],
        case: None,
        reason: Some("no per-kernel case yet: argmax with its softmax probability, the samplers and top-k mask, DiffusionGemma's sampler, and the quantized embedding gathers (B-S5G-LEFT)"),
    },
    Row {
        stems: &[
            Stem::Prefix("copy_"),
        ],
        unit: None,
        allowed: &[],
        narrow: &[],
        router: false,
        orders: &[],
        case: Some("plumbing"),
        reason: None,
    },
    Row {
        stems: &[
            Stem::Prefix("gather_"),
            Stem::Prefix("id_"),
            Stem::Prefix("params_"),
        ],
        unit: None,
        allowed: &[],
        narrow: &[],
        router: false,
        orders: &[],
        case: None,
        reason: Some("no per-kernel case yet: integer and row gathers and the decode replay's id log and parameter advance, which move data without rounding it (B-S5G-LEFT)"),
    },
    Row {
        stems: &[
            Stem::Prefix("hyper_"),
        ],
        unit: Some(ComputeUnit::Scalar),
        allowed: &[],
        narrow: &[],
        router: false,
        orders: &[],
        case: None,
        reason: Some("no per-kernel case yet: the hyper-connection mixes, which multiply streams but declare no Precision at their dispatch (B-S5G-LEFT)"),
    },
    Row {
        stems: &[
            Stem::Exact("moe_topk"),
        ],
        unit: Some(ComputeUnit::Scalar),
        allowed: &[],
        narrow: &[],
        router: false,
        orders: &[],
        case: Some("moe_router"),
        reason: None,
    },
    Row {
        stems: &[
            Stem::Exact("moe_accumulate"),
            Stem::Exact("moe_accumulate_scaled"),
            Stem::Exact("moe_scatter_reduce"),
            Stem::Exact("moe_weight_scale"),
        ],
        unit: Some(ComputeUnit::Scalar),
        allowed: &[],
        narrow: &[],
        router: false,
        orders: &[],
        case: Some("moe_accumulate"),
        reason: None,
    },
    Row {
        stems: &[
            Stem::Prefix("moe_bucket_"),
            Stem::Exact("moe_ep_band_remap"),
            Stem::Exact("moe_sample"),
            Stem::Exact("moe_shared_expert_add"),
        ],
        unit: Some(ComputeUnit::Scalar),
        allowed: &[],
        narrow: &[],
        router: false,
        orders: &[],
        case: None,
        reason: Some("no per-kernel case yet: the batched arm's bucket sort, the expert-parallel band remap, diffusion-gemma's expert sampler and the shared expert's gated add (B-S5H-LEFT)"),
    },
    Row {
        stems: &[
            Stem::Prefix("exl3_dequant_"),
        ],
        unit: Some(ComputeUnit::Scalar),
        allowed: &[],
        narrow: &[Store::F16],
        router: false,
        orders: &[],
        case: Some("exl3_dequant"),
        reason: None,
    },
    Row {
        stems: &[
            Stem::Prefix("exl3_mmv_"),
        ],
        unit: Some(ComputeUnit::Fma),
        allowed: &[F32_LINEAR],
        narrow: &[],
        router: false,
        orders: &[],
        case: Some("exl3_mmv"),
        reason: None,
    },
    Row {
        stems: &[
            Stem::Exact("deltanet_prep"),
        ],
        unit: Some(ComputeUnit::Coopmat),
        allowed: &[],
        narrow: &[],
        router: false,
        orders: &[],
        case: None,
        reason: Some("no per-kernel case yet: the chunked DeltaNet's preparation, which multiplies on cooperative matrices but declares no Precision at its dispatch, so the allowed set stays empty (B-S5H-LEFT, B-PRECISION-UNDECLARED)"),
    },
    Row {
        stems: &[
            Stem::Prefix("conv1d_"),
            Stem::Prefix("shortconv"),
        ],
        unit: Some(ComputeUnit::Scalar),
        allowed: &[],
        narrow: &[],
        router: false,
        orders: &[],
        case: Some("conv"),
        reason: None,
    },
    Row {
        stems: &[
            Stem::Exact("deltanet"),
        ],
        unit: Some(ComputeUnit::Scalar),
        allowed: &[],
        narrow: &[],
        router: false,
        orders: &[],
        case: Some("deltanet"),
        reason: None,
    },
    Row {
        stems: &[
            Stem::Prefix("deltanet_gates"),
            Stem::Exact("deltanet_chunked"),
            Stem::Exact("deltanet_norm"),
            Stem::Exact("deltanet_scan"),
            Stem::Exact("deltanet_seq"),
            Stem::Exact("deltanet_strided"),
        ],
        unit: Some(ComputeUnit::Scalar),
        allowed: &[],
        narrow: &[],
        router: false,
        orders: &[],
        case: None,
        reason: Some("no per-kernel case yet: the chunked and sequence-split DeltaNet kernels and the strided build (B-S5H-LEFT)"),
    },
    Row {
        stems: &[
            Stem::Prefix("coopmat_"),
        ],
        unit: Some(ComputeUnit::Int8Coopmat),
        allowed: &[],
        narrow: &[],
        router: false,
        orders: &[],
        case: None,
        reason: Some("a diagnostic probe, not dispatched by a model run; no per-kernel case planned"),
    },
    Row {
        stems: &[
            Stem::Prefix("bw_"),
            Stem::Exact("spec_probe"),
            Stem::Prefix("wave64_"),
        ],
        unit: None,
        allowed: &[],
        narrow: &[],
        router: false,
        orders: &[],
        case: None,
        reason: Some("a diagnostic probe, not dispatched by a model run; no per-kernel case planned"),
    },
];

// Every output stem the build script was asked to write, from its `builds` list (the file it
// generates beside `shader_fingerprint.rs`), so a stale `.spv` left in `OUT_DIR` by a removed
// kernel cannot stand in for one.
#[cfg(test)]
include!(concat!(env!("OUT_DIR"), "/built_stems.rs"));
// `BUILT_ARGS`, from the same file, lists each stem with the `glslc` arguments it is built with.

/// Every way `table` fails to describe `stems`, each as one message that lists what is wrong.
/// Empty when the table is complete and consistent.
#[cfg(test)]
fn check(table: &[Row], stems: &[&str]) -> Vec<String> {
    let mut problems = Vec::new();
    if stems.is_empty() {
        problems.push("no built stems: the check ran over nothing".to_string());
    }
    let mut unmatched = Vec::new();
    let mut doubled = Vec::new();
    let mut matcher_hit: Vec<Vec<bool>> =
        table.iter().map(|r| vec![false; r.stems.len()]).collect();
    for stem in stems {
        let hits: Vec<usize> = (0..table.len())
            .filter(|&i| table[i].matches(stem))
            .collect();
        for (row, hit) in table.iter().zip(&mut matcher_hit) {
            for (matcher, hit) in row.stems.iter().zip(hit) {
                *hit |= matcher.matches(stem);
            }
        }
        match hits.as_slice() {
            [] => unmatched.push(*stem),
            [_] => {}
            _ => doubled.push(format!(
                "{stem} (rows {})",
                hits.iter()
                    .map(|i| i.to_string())
                    .collect::<Vec<_>>()
                    .join(", ")
            )),
        }
    }
    if !unmatched.is_empty() {
        problems.push(format!(
            "built stems no row covers: {}",
            unmatched.join(", ")
        ));
    }
    if !doubled.is_empty() {
        problems.push(format!(
            "built stems more than one row covers: {}",
            doubled.join(", ")
        ));
    }
    let mut dead = Vec::new();
    for (i, (row, hit)) in table.iter().zip(&matcher_hit).enumerate() {
        for (matcher, _) in row.stems.iter().zip(hit).filter(|(_, &hit)| !hit) {
            dead.push(format!("row {i} ({matcher:?})"));
        }
    }
    if !dead.is_empty() {
        problems.push(format!(
            "matchers that match no built stem: {}",
            dead.join(", ")
        ));
    }
    for (i, row) in table.iter().enumerate() {
        let name = row.name(i);
        match (row.case, row.reason) {
            (Some(_), Some(_)) => problems.push(format!("{name} has both a case and a reason")),
            (None, None) => problems.push(format!("{name} has neither a case nor a reason")),
            _ => {}
        }
        if !row.allowed.is_empty() && row.unit.is_none() {
            problems.push(format!(
                "{name} allows precisions but names no compute unit to run them on"
            ));
        }
        for (at, p) in row.allowed.iter().enumerate() {
            if row.allowed[..at].contains(p) {
                problems.push(format!("{name} lists the precision {p:?} twice"));
            }
        }
        for (at, s) in row.narrow.iter().enumerate() {
            if row.narrow[..at].contains(s) {
                problems.push(format!("{name} lists the store {s:?} twice"));
            }
        }
    }
    problems
}

/// Whether `unit` is one of the matrix or dot-product units, whose dispatches must declare the
/// precision they ran in.
#[cfg(test)]
fn is_matrix_unit(unit: ComputeUnit) -> bool {
    !matches!(unit, ComputeUnit::Fma | ComputeUnit::Scalar)
}

/// Whether a kernel of `unit` can run a dispatch declared `prec`, or why not. The unit decides
/// what the operands can be: a cooperative-matrix tile takes f16 or bf16 operands (an f32
/// activation would be rounded to f16 on its way in, which an `Act::F32` descriptor denies), an
/// integer unit takes int8 activations, and plain multiply-adds run f32 arithmetic. A kernel with
/// no unit or only [`ComputeUnit::Scalar`] arithmetic declares nothing.
#[cfg(test)]
fn unit_admits(unit: Option<ComputeUnit>, prec: &Precision) -> Result<(), String> {
    use infr_core::precision::Math;
    let math = prec.math();
    let ok = match unit {
        None | Some(ComputeUnit::Scalar) => false,
        Some(ComputeUnit::Coopmat | ComputeUnit::CoopVec) => {
            matches!(math, Math::F16Operand | Math::Bf16Operand)
        }
        Some(ComputeUnit::Bf16Dot) => matches!(math, Math::Bf16Operand),
        Some(ComputeUnit::Int8Coopmat | ComputeUnit::Dp4a) => matches!(math, Math::Int8(_)),
        Some(ComputeUnit::Fp8Coopmat) => matches!(math, Math::Fp8),
        Some(ComputeUnit::Fma) => matches!(math, Math::F32),
    };
    if ok {
        Ok(())
    } else {
        Err(format!("a {unit:?} kernel cannot run {prec:?} ({math:?})"))
    }
}

/// Every row whose allowed descriptors its own compute unit cannot run, or whose `router` mark
/// violates plan 23 S5i (a router-marked row must allow only f32 activations with f32 weights).
#[cfg(test)]
fn rule_violations(table: &[Row]) -> Vec<String> {
    let mut out = Vec::new();
    for (i, row) in table.iter().enumerate() {
        if row.router {
            if row.allowed.is_empty() {
                out.push(format!(
                    "{}: marked router but allows no precision (must allow only f32 activations with f32 weights)",
                    row.name(i)
                ));
            }
            for p in row.allowed {
                if !p.is_f32_linear() {
                    out.push(format!(
                        "{}: marked router but allows {p:?} (must allow only f32 activations with f32 weights)",
                        row.name(i)
                    ));
                }
            }
        }
        for p in row.allowed {
            if let Err(why) = unit_admits(row.unit, p) {
                out.push(format!("{}: {why}", row.name(i)));
            }
        }
    }
    out
}

/// The row of `table` that covers `kernel`, or why there is not exactly one.
pub(crate) fn row_of<'a>(table: &'a [Row], kernel: &str) -> Result<&'a Row, String> {
    let mut hits = table.iter().filter(|r| r.matches(kernel));
    match (hits.next(), hits.next()) {
        (Some(row), None) => Ok(row),
        (None, _) => Err(format!("no row covers the kernel `{kernel}`")),
        (Some(_), Some(_)) => Err(format!("more than one row covers the kernel `{kernel}`")),
    }
}

/// Whether `kernel`'s row in [`TABLE`] marks it a router row whose allowed descriptors are
/// strictly f32 activations with f32 weights (plan 23 S5i, conditions 1 and 2).
pub(crate) fn is_f32_router_kernel(kernel: &str) -> bool {
    row_of(TABLE, kernel).is_ok_and(Row::is_f32_router)
}

/// `tag` against `table`: its kernel's row must list the descriptor the dispatch declared, state
/// the order it declared (none declared passes: an unmeasured device declares none), the
/// row's compute unit must be able to run it, its `router_row` flag must match the row, and a
/// router op or router row must not declare non-f32 arithmetic. A tag that carries no descriptor
/// passes only on a kernel with no matrix unit: it declared no matrix or attention arithmetic, and
/// says what it rounded instead.
#[cfg(test)]
fn check_tag_in(table: &[Row], tag: &infr_core::precision::DispatchTag) -> Result<(), String> {
    use infr_core::precision::{Math, OpRole};
    let row = row_of(table, tag.kernel)?;
    if tag.router_row != row.is_f32_router() {
        return Err(format!(
            "`{}` tagged router_row={}, but its table row has is_f32_router={}",
            tag.kernel,
            tag.router_row,
            row.is_f32_router()
        ));
    }
    if let Some(ReduceOrder::Int8Lanes { order, .. }) = tag.order {
        let stated = row.order_of(tag.kernel);
        if stated != Some(order) {
            return Err(format!(
                "`{}` declared the order {order:?}, its table row states {stated:?}",
                tag.kernel
            ));
        }
    }
    let Some(prec) = tag.prec else {
        return match row.unit {
            Some(unit) if is_matrix_unit(unit) => Err(format!(
                "`{}` ran on {unit:?} and declared no precision",
                tag.kernel
            )),
            _ => Ok(()),
        };
    };
    if tag.role == OpRole::Router && prec.math() != Math::F32 {
        return Err(format!(
            "`{}` ran as router with non-f32 precision {prec:?}",
            tag.kernel
        ));
    }
    if row.router && !prec.is_f32_linear() {
        return Err(format!(
            "`{}` is a router row but declared {prec:?} (must be f32 activations with f32 weights)",
            tag.kernel
        ));
    }
    if !row.allowed.contains(&prec) {
        return Err(format!(
            "`{}` declared {prec:?}, which its row does not allow",
            tag.kernel
        ));
    }
    unit_admits(row.unit, &prec).map_err(|why| format!("`{}`: {why}", tag.kernel))
}

/// [`check_tag_in`] over [`TABLE`]; the per-op GPU harness (S5d) holds every tag a run recorded
/// to it.
#[cfg(test)]
pub(crate) fn check_tag(tag: &infr_core::precision::DispatchTag) -> Result<(), String> {
    check_tag_in(TABLE, tag)
}

/// What the scan finds in a kernel of `unit`: the scan names the units it can tell apart, and
/// finds none in a kernel of [`ComputeUnit::Fma`], [`ComputeUnit::Scalar`] or no unit.
#[cfg(test)]
fn scan_of(unit: Option<ComputeUnit>) -> Vec<ComputeUnit> {
    match unit {
        None | Some(ComputeUnit::Fma | ComputeUnit::Scalar) => Vec::new(),
        Some(u) => vec![u],
    }
}

/// Every stem whose source, as scanned, uses units its row does not name, or cooperative matrices
/// of an f16 or bf16 element type its row's descriptors do not match. The scan has the element
/// type of `coopmat<T, ...>` only: a [`ComputeUnit::CoopVec`] or [`ComputeUnit::Bf16Dot`] row is
/// held to its unit, not to an operand type.
#[cfg(test)]
fn scan_disagreements(table: &[Row], scans: &[(&str, crate::shader_scan::Scan)]) -> Vec<String> {
    use infr_core::precision::Math;
    let mut out = Vec::new();
    for (stem, scan) in scans {
        let row = match row_of(table, stem) {
            Ok(row) => row,
            Err(why) => {
                out.push(why);
                continue;
            }
        };
        if scan.units != scan_of(row.unit) {
            out.push(format!(
                "{stem}: the source uses {:?}, its row says {:?}",
                scan.units, row.unit
            ));
        }
        if row.unit == Some(ComputeUnit::Coopmat) {
            for p in row.allowed {
                let needs = match p.math() {
                    Math::F16Operand => "float16_t",
                    Math::Bf16Operand => "bfloat16_t",
                    _ => continue,
                };
                if !scan.half_types.contains(&needs) {
                    out.push(format!(
                        "{stem}: its row allows {needs} operands, its matrices are {:?}",
                        scan.half_types
                    ));
                }
            }
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;
    use infr_core::emulate::order::BlockSum;

    /// A row of `stems` with a reason, the rest empty.
    fn row(stems: &'static [Stem]) -> Row {
        Row {
            stems,
            unit: None,
            allowed: &[],
            narrow: &[],
            router: false,
            orders: &[],
            case: None,
            reason: Some("a reason"),
        }
    }

    /// Two rows over four stems: the baseline each fault below is planted in.
    fn clean() -> (Vec<Row>, Vec<&'static str>) {
        (
            vec![
                row(&[Stem::Prefix("gemm_")]),
                row(&[Stem::Exact("rope"), Stem::Exact("rope_f16")]),
            ],
            vec!["gemm_a", "gemm_b", "rope", "rope_f16"],
        )
    }

    #[test]
    fn a_complete_table_has_no_problems() {
        let (table, stems) = clean();
        assert_eq!(check(&table, &stems), Vec::<String>::new());
    }

    #[test]
    fn stems_match_by_exact_name_or_prefix() {
        assert!(Stem::Exact("rope").matches("rope"));
        assert!(!Stem::Exact("rope").matches("rope_f16"));
        assert!(Stem::Prefix("gemm_").matches("gemm_a"));
        assert!(!Stem::Prefix("gemm_").matches("gemm"));
    }

    #[test]
    fn an_unmatched_stem_is_listed() {
        let (table, mut stems) = clean();
        stems.push("new_kernel");
        let problems = check(&table, &stems);
        assert_eq!(problems.len(), 1, "{problems:?}");
        assert!(
            problems[0].contains("no row covers: new_kernel"),
            "{problems:?}"
        );
    }

    #[test]
    fn a_deleted_row_leaves_its_stems_unmatched() {
        let (mut table, stems) = clean();
        table.pop();
        let problems = check(&table, &stems);
        assert!(
            problems
                .iter()
                .any(|p| p.contains("no row covers: rope, rope_f16")),
            "{problems:?}"
        );
    }

    #[test]
    fn a_row_matching_nothing_is_listed() {
        let (mut table, stems) = clean();
        table.push(row(&[Stem::Exact("deleted_kernel")]));
        let problems = check(&table, &stems);
        assert_eq!(problems.len(), 1, "{problems:?}");
        assert!(
            problems[0].contains("match no built stem: row 2"),
            "{problems:?}"
        );
    }

    #[test]
    fn a_stem_two_rows_cover_is_listed() {
        let (mut table, stems) = clean();
        table.push(row(&[Stem::Exact("gemm_a")]));
        let problems = check(&table, &stems);
        assert_eq!(problems.len(), 1, "{problems:?}");
        assert!(problems[0].contains("gemm_a (rows 0, 2)"), "{problems:?}");
    }

    #[test]
    fn a_row_with_both_a_case_and_a_reason_is_listed() {
        let (mut table, stems) = clean();
        table[0].case = Some("a_case");
        let problems = check(&table, &stems);
        assert_eq!(problems.len(), 1, "{problems:?}");
        assert!(
            problems[0].contains("both a case and a reason"),
            "{problems:?}"
        );
    }

    #[test]
    fn a_row_with_neither_a_case_nor_a_reason_is_listed() {
        let (mut table, stems) = clean();
        table[1].reason = None;
        let problems = check(&table, &stems);
        assert_eq!(problems.len(), 1, "{problems:?}");
        assert!(
            problems[0].contains("neither a case nor a reason"),
            "{problems:?}"
        );
        // A case alone is complete.
        table[1].case = Some("a_case");
        assert!(check(&table, &stems).is_empty());
    }

    #[test]
    fn an_empty_stem_list_is_listed() {
        let (table, _) = clean();
        let problems = check(&table, &[]);
        assert!(
            problems.iter().any(|p| p.contains("ran over nothing")),
            "{problems:?}"
        );
    }

    #[test]
    fn a_dead_matcher_in_a_live_row_is_listed() {
        let (mut table, stems) = clean();
        table[1].stems = &[
            Stem::Exact("rope"),
            Stem::Exact("rope_f16"),
            Stem::Exact("rope_removed"),
        ];
        let problems = check(&table, &stems);
        assert_eq!(problems.len(), 1, "{problems:?}");
        assert!(
            problems[0].contains("row 1 (Exact(\"rope_removed\"))"),
            "{problems:?}"
        );
    }

    #[test]
    fn allowed_precisions_need_a_unit_and_no_repeats() {
        let (mut table, stems) = clean();
        table[0].allowed = &[F32_LINEAR];
        let problems = check(&table, &stems);
        assert_eq!(problems.len(), 1, "{problems:?}");
        assert!(
            problems[0].contains("names no compute unit"),
            "{problems:?}"
        );
        table[0].unit = Some(ComputeUnit::Fma);
        assert!(check(&table, &stems).is_empty());
        table[0].allowed = &[F32_LINEAR, F32_LINEAR];
        table[1].narrow = &[Store::F16, Store::F16];
        let problems = check(&table, &stems);
        assert_eq!(problems.len(), 2, "{problems:?}");
        assert!(problems
            .iter()
            .any(|p| p.contains("precision") && p.contains("twice")));
        assert!(problems.iter().any(|p| p.contains("store F16 twice")));
    }

    /// Every built kernel is covered by exactly one row, every row covers a built kernel, and
    /// every row has a case or a reason, never both or neither. A kernel added to the build list
    /// fails here until it has a row saying what it computes in.
    #[test]
    fn every_built_kernel_has_a_row() {
        let problems = check(TABLE, BUILT_STEMS);
        assert!(problems.is_empty(), "{}", problems.join("\n"));
    }

    /// The descriptor an f16-operand cooperative-matrix GEMM declares, and an f32 one.
    const F16_TILE: Precision = Precision::Linear {
        act: Act::F16,
        weight: Weight::F16 { exact: false },
        acc: Acc::F32,
    };

    fn tagged(kernel: &'static str, prec: Option<Precision>) -> infr_core::precision::DispatchTag {
        use infr_core::precision::{DispatchTag, OpRole, Part, Phase};
        DispatchTag {
            phase: Phase::Prefill,
            role: OpRole::Linear,
            op: "linear",
            graph: 0,
            index: 0,
            part: Part::Whole,
            prec,
            rounds: None,
            kv: None,
            kernel,
            router_row: false,
            order: None,
        }
    }

    fn one_row(unit: Option<ComputeUnit>, allowed: &'static [Precision]) -> Vec<Row> {
        vec![Row {
            unit,
            allowed,
            ..row(&[Stem::Exact("k")])
        }]
    }

    /// `check_tag` holds a declared order to its kernel's row: another order than the row's, or
    /// any order on a kernel whose row states none, is an error. No declared order passes.
    #[test]
    fn a_declared_order_the_row_does_not_state_fails_the_check() {
        let with = |kernel, lanes: Option<usize>| infr_core::precision::DispatchTag {
            order: lanes.map(|n| ReduceOrder::Int8Lanes {
                order: int8_lanes(n, Term::ScaledThenMinusMin),
                form: Term::ScaledThenMinusMin.form(),
                block_sum: BlockSum::Elements,
            }),
            ..tagged(kernel, Some(int8(Q8_PLAIN)))
        };
        let check = |kernel, lanes| check_tag(&with(kernel, lanes));
        check("native_mmv_mrow_q4k", Some(64)).unwrap();
        check("native_mmv_mrow_q4k", None).unwrap();
        check("native_mmv_mrow_q2k_m16", None).unwrap();
        for (kernel, lanes) in [("native_mmv_mrow_q4k", 16), ("native_mmv_mrow_q2k_m16", 64)] {
            let err = check(kernel, Some(lanes)).unwrap_err();
            assert!(err.contains("declared the order"), "{kernel}: {err}");
        }
    }

    /// The order the recorder declares for each int8 GEMV build it can pick is the one the table
    /// states for that stem, none where the table states none, and the table states no order for
    /// a stem the recorder cannot pick.
    #[test]
    fn the_recorders_int8_gemv_orders_are_the_tables() {
        use crate::recorder::{mmv_mrow_order, mmv_mrow_variant, MmvO4};
        use infr_core::DType;

        let mut vk = infr_core::config::VulkanCfg::default();
        let mut declared = std::collections::BTreeSet::new();
        for dtype in [
            DType::Q4_0,
            DType::Q4_1,
            DType::Q5_0,
            DType::Q5_1,
            DType::Q8_0,
            DType::Q2K,
            DType::Q3K,
            DType::Q4K,
            DType::Q5K,
            DType::Q6K,
            DType::Iq4Nl,
            DType::Iq4Xs,
            DType::Q2_0,
            DType::Pq2_0,
        ] {
            // Bit 0: `mmv_m4`; bit 1: the four-output builds; bit 2: the packed Q4_K header.
            for knobs in 0..8u32 {
                vk.mmv_m4 = knobs & 1 != 0;
                let o4 = MmvO4 {
                    max_in_f: 0,
                    all_widths: knobs & 2 != 0,
                    q4k_packed_meta: knobs & 4 != 0,
                };
                for (rows, res) in (1..=16).flat_map(|r| [(r, false), (r, true)]) {
                    let Some((stem, _, outs)) = mmv_mrow_variant(&vk, dtype, rows, 4096, res, o4)
                    else {
                        continue;
                    };
                    let row = row_of(TABLE, stem).unwrap();
                    let order = mmv_mrow_order(dtype, outs).map(|(order, _)| order);
                    assert_eq!(order, row.order_of(stem), "{stem} rows={rows} outs={outs}");
                    if order.is_some() {
                        declared.insert(stem);
                    }
                }
            }
        }
        let mut stated: Vec<&str> = TABLE
            .iter()
            .flat_map(|row| {
                row.orders
                    .iter()
                    .flat_map(|(_, stems)| stems.iter().copied())
            })
            .collect();
        stated.sort_unstable();
        assert_eq!(stated, declared.into_iter().collect::<Vec<_>>());
    }

    #[test]
    fn every_rows_allowed_descriptors_fit_its_unit() {
        let problems = rule_violations(TABLE);
        assert!(problems.is_empty(), "{}", problems.join("\n"));
        assert!(
            TABLE.iter().any(|r| !r.allowed.is_empty()),
            "no row allows anything: the rule checked nothing"
        );
    }

    #[test]
    fn an_f32_descriptor_on_a_coopmat_row_is_a_violation() {
        let table = one_row(Some(ComputeUnit::Coopmat), &[F32_LINEAR]);
        let problems = rule_violations(&table);
        assert_eq!(problems.len(), 1, "{problems:?}");
        assert!(problems[0].contains("Coopmat"), "{problems:?}");
        assert!(rule_violations(&one_row(Some(ComputeUnit::Coopmat), &[F16_TILE])).is_empty());
    }

    #[test]
    fn each_unit_admits_its_own_operands_only() {
        let cases: [(ComputeUnit, Precision, bool); 8] = [
            (ComputeUnit::Fma, F32_LINEAR, true),
            (ComputeUnit::Fma, F16_TILE, false),
            (ComputeUnit::Coopmat, F16_TILE, true),
            (ComputeUnit::Coopmat, ATTN_F32, false),
            (ComputeUnit::Coopmat, ATTN_FLASH, true),
            (ComputeUnit::Dp4a, F32_LINEAR, false),
            (ComputeUnit::Fp8Coopmat, FP8, true),
            (ComputeUnit::Int8Coopmat, FP8, false),
        ];
        for (unit, prec, ok) in cases {
            assert_eq!(
                unit_admits(Some(unit), &prec).is_ok(),
                ok,
                "{unit:?} with {prec:?}"
            );
        }
        assert!(unit_admits(Some(ComputeUnit::Scalar), &F32_LINEAR).is_err());
        assert!(unit_admits(None, &F32_LINEAR).is_err());
    }

    #[test]
    fn a_synthetic_f32_tag_on_a_coopmat_kernel_fails() {
        // The row lists the f32 descriptor, so only the unit can refuse it.
        let table = one_row(Some(ComputeUnit::Coopmat), &[F32_LINEAR]);
        let err = check_tag_in(&table, &tagged("k", Some(F32_LINEAR))).unwrap_err();
        assert!(err.contains("cannot run"), "{err}");
    }

    #[test]
    fn a_tag_the_row_does_not_list_fails() {
        let table = one_row(Some(ComputeUnit::Coopmat), &[F16_TILE]);
        let err = check_tag_in(&table, &tagged("k", Some(F32_LINEAR))).unwrap_err();
        assert!(err.contains("does not allow"), "{err}");
        assert!(check_tag_in(&table, &tagged("k", Some(F16_TILE))).is_ok());
        assert!(check_tag_in(&table, &tagged("other", None)).is_err());
    }

    /// The real table: a coopmat GEMM tile refuses an f32 tag and takes an f16 one.
    #[test]
    fn a_real_coopmat_kernel_refuses_an_f32_tag() {
        let kernel = "native_gemm_warp_bf16";
        let row = row_of(TABLE, kernel).unwrap();
        assert_eq!(row.unit, Some(ComputeUnit::Coopmat));
        assert!(check_tag(&tagged(kernel, Some(F32_LINEAR))).is_err());
        assert!(check_tag(&tagged(kernel, Some(row.allowed[0]))).is_ok());
    }

    /// Every built stem's source, preprocessed by `glslc -E` under the flags it is built with,
    /// uses the compute unit its row names.
    #[test]
    fn every_rows_compute_unit_is_the_scans() {
        assert_eq!(
            BUILT_ARGS.len(),
            BUILT_STEMS.len(),
            "a stem is built twice, or the argument list lost one"
        );
        let started = std::time::Instant::now();
        let scans = crate::shader_scan::scan_all(BUILT_ARGS);
        eprintln!(
            "scanned {} stems with glslc -E in {:.2?}",
            scans.len(),
            started.elapsed()
        );
        assert_eq!(scans.len(), BUILT_STEMS.len(), "a stem was not scanned");
        let problems = scan_disagreements(TABLE, &scans);
        assert!(problems.is_empty(), "{}", problems.join("\n"));
        let with_unit = scans.iter().filter(|(_, s)| !s.units.is_empty()).count();
        assert!(
            with_unit >= 20,
            "only {with_unit} stems use a unit: the scan reads nothing"
        );
    }

    /// A scan of real stems under their own defines: the preprocessor honours `-DBF16CM`.
    #[test]
    fn the_scan_follows_the_stems_defines() {
        let args = |stem: &str| {
            BUILT_ARGS
                .iter()
                .find(|(s, _)| *s == stem)
                .unwrap_or_else(|| panic!("no built stem {stem}"))
                .1
        };
        let bf16 = crate::shader_scan::scan_args(args("native_gemm_warp_bf16cm"));
        assert_eq!(bf16.half_types, ["bfloat16_t"]);
        let f16 = crate::shader_scan::scan_args(args("native_gemm_warp_bf16"));
        assert_eq!(f16.half_types, ["float16_t"]);
    }

    fn scanned(code: &str) -> Vec<(&'static str, crate::shader_scan::Scan)> {
        vec![("k", crate::shader_scan::scan_text(code))]
    }

    #[test]
    fn a_coopmat_source_against_an_fma_row_is_a_disagreement() {
        let src = "coopmat<float16_t, S, 16, 16, U> a; c = coopMatMulAdd(a, b, c);";
        let fma = one_row(Some(ComputeUnit::Fma), &[]);
        let problems = scan_disagreements(&fma, &scanned(src));
        assert_eq!(problems.len(), 1, "{problems:?}");
        assert!(problems[0].contains("Coopmat"), "{problems:?}");
        let coopmat = one_row(Some(ComputeUnit::Coopmat), &[F16_TILE]);
        assert!(scan_disagreements(&coopmat, &scanned(src)).is_empty());
        // A row that names a unit the source does not use fails the other way.
        let plain = scanned("float x = a * b;");
        let problems = scan_disagreements(&coopmat, &plain);
        assert!(problems[0].contains("uses []"), "{problems:?}");
    }

    #[test]
    fn a_bf16_descriptor_on_an_f16_coopmat_source_is_a_disagreement() {
        let src = "coopmat<float16_t, S, 16, 16, U> a; c = coopMatMulAdd(a, b, c);";
        let bf16 = one_row(Some(ComputeUnit::Coopmat), BF16_OPERAND);
        let problems = scan_disagreements(&bf16, &scanned(src));
        assert_eq!(problems.len(), 1, "{problems:?}");
        assert!(problems[0].contains("bfloat16_t"), "{problems:?}");
    }

    #[test]
    fn a_tag_with_no_precision_fails_on_a_matrix_unit() {
        let coopmat = one_row(Some(ComputeUnit::Coopmat), &[F16_TILE]);
        let err = check_tag_in(&coopmat, &tagged("k", None)).unwrap_err();
        assert!(err.contains("declared no precision"), "{err}");
        for unit in [None, Some(ComputeUnit::Scalar), Some(ComputeUnit::Fma)] {
            assert!(check_tag_in(&one_row(unit, &[]), &tagged("k", None)).is_ok());
        }
    }

    /// Plan 23 S5i: the real table marks strictly the f32-weight router GEMV builds (`linear_f32*`)
    /// as router rows, every router row allows only `F32_WEIGHT_LINEAR`, and non-router rows
    /// (`linear_f16`, `native_gemm_fma_f32`, `native_q4k`, `native_mmv_mrow_q4k`) are not marked.
    #[test]
    fn every_router_row_allows_only_f32_weights_and_activations() {
        let router_stems = [
            "linear_f32_mo",
            "linear_f32r",
            "linear_f32r_mrow4_v4",
            "linear_f32r_mrow8",
            "linear_f32r_mrow8_v4",
            "linear_f32r_v4",
        ];
        for stem in router_stems {
            assert!(
                is_f32_router_kernel(stem),
                "{stem} should be a router kernel"
            );
            let row = row_of(TABLE, stem).unwrap();
            assert!(row.router, "{stem}");
            assert_eq!(row.allowed, &[F32_WEIGHT_LINEAR], "{stem}");
        }
        let mut built_router_stems: Vec<&str> = BUILT_STEMS
            .iter()
            .copied()
            .filter(|stem| is_f32_router_kernel(stem))
            .collect();
        built_router_stems.sort_unstable();
        assert_eq!(
            built_router_stems, router_stems,
            "unexpected built stems marked router in TABLE"
        );
        for stem in [
            "linear_f16",
            "linear_bf16",
            "native_q4k",
            "native_q8_0",
            "native_gemm_fma_f32",
            "native_gemm_mmq_q4k_xp",
            "native_mmv_mrow_q4k",
            "gemm_proj",
        ] {
            assert!(
                !is_f32_router_kernel(stem),
                "{stem} must not be marked a router kernel"
            );
        }
        for row in TABLE.iter().filter(|r| r.router) {
            assert!(row.is_f32_router(), "{row:?}");
        }
    }

    /// Plan 23 S5i: a row marked `router: true` that allows int8, f16, widened weights, or no
    /// precision at all is rejected by `rule_violations`.
    #[test]
    fn a_router_row_allowing_non_f32_or_widened_weight_is_a_violation() {
        const INT8_ONLY: &[Precision] = &[int8(Q8_PLAIN)];
        const F16_ONLY: &[Precision] = &[F16_TILE];
        const WIDENED_ONLY: &[Precision] = &[F32_LINEAR];
        const MIXED: &[Precision] = &[F32_WEIGHT_LINEAR, int8(Q8_PLAIN)];
        let router_row = |unit, allowed| {
            vec![Row {
                unit,
                allowed,
                router: true,
                ..row(&[Stem::Exact("k")])
            }]
        };
        assert!(
            rule_violations(&router_row(Some(ComputeUnit::Fma), &[F32_WEIGHT_LINEAR])).is_empty()
        );
        for (label, unit, allowed) in [
            ("int8", Some(ComputeUnit::Dp4a), INT8_ONLY),
            ("f16 coopmat", Some(ComputeUnit::Coopmat), F16_ONLY),
            ("widened weight", Some(ComputeUnit::Fma), WIDENED_ONLY),
            ("mixed f32 and int8", Some(ComputeUnit::Fma), MIXED),
            ("empty allowed", Some(ComputeUnit::Fma), &[][..]),
        ] {
            let problems = rule_violations(&router_row(unit, allowed));
            assert!(
                problems.iter().any(|p| p.contains("marked router")),
                "{label}: {problems:?}"
            );
        }
    }

    /// Plan 23 S5i: `check_tag` accepts an f32 router on `linear_f32r_v4` (exempt) and a dense f32
    /// Linear on `linear_f32r_v4` (not exempt), and rejects a router declared int8 (on either a
    /// router kernel or an int8 kernel) and a mismatched `router_row` flag.
    #[test]
    fn check_tag_enforces_router_precision_and_flag() {
        use infr_core::precision::{DispatchTag, OpRole, Part, Phase};
        let mk = |role, kernel, prec, router_row| DispatchTag {
            phase: Phase::Prefill,
            role,
            op: if role == OpRole::Router {
                "MoeRoute"
            } else {
                "Linear"
            },
            graph: 0,
            index: 0,
            part: Part::Whole,
            prec: Some(prec),
            rounds: None,
            kv: None,
            kernel,
            router_row,
            order: None,
        };
        // Valid f32 router: passes check_tag and is exempt.
        let router_f32 = mk(OpRole::Router, "linear_f32r_v4", F32_WEIGHT_LINEAR, true);
        assert!(check_tag(&router_f32).is_ok());
        assert!(router_f32.is_router_exempt());
        // Valid dense f32 Linear on the same kernel: passes check_tag and is NOT exempt.
        let dense_f32 = mk(OpRole::Linear, "linear_f32r_v4", F32_WEIGHT_LINEAR, true);
        assert!(check_tag(&dense_f32).is_ok());
        assert!(!dense_f32.is_router_exempt());
        // Router declared int8 on a router kernel: fails check_tag.
        let router_int8_on_f32 = mk(OpRole::Router, "linear_f32r_v4", int8(Q8_PLAIN), true);
        assert!(check_tag(&router_int8_on_f32).is_err());
        // Router declared int8 on an int8 kernel: fails check_tag.
        let router_int8_on_dp4a = mk(
            OpRole::Router,
            "native_mmv_mrow_q4_0",
            int8(Q8_PLAIN),
            false,
        );
        let err = check_tag(&router_int8_on_dp4a).unwrap_err();
        assert!(err.contains("ran as router with non-f32"), "{err}");
        // Forged `router_row: true` on a non-router kernel: fails check_tag.
        let forged = mk(
            OpRole::Router,
            "native_gemm_fma_f32",
            F32_WEIGHT_LINEAR,
            true,
        );
        let err = check_tag(&forged).unwrap_err();
        assert!(err.contains("router_row=true"), "{err}");
    }
}
