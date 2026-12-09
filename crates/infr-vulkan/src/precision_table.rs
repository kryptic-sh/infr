//! The kernel-to-precision table, a second and independent statement of what each built kernel
//! computes in (plan 23, S5). Production keeps declaring at the dispatch site
//! ([`crate::recorder::Recorder::math`], [`crate::recorder::Recorder::rounds`]) and never reads
//! this module: it exists so a test can hold the two against each other.
//!
//! A [`Row`] is a family of build output stems (the names `build.rs` writes as `<stem>.spv`, which
//! are also what [`crate::VulkanBackend::built_kernel_names`] and a dispatch tag's kernel name
//! carry), the compute unit those kernels multiply on, the [`Precision`] descriptors a dispatch of
//! them may declare, and the narrow stores they make. Each row has exactly one of a harness case
//! (the test that holds the kernel near its emulation) and a reason there is none yet.
//! [`every_built_kernel_has_a_row`] keeps the table complete: a kernel added to `build.rs` fails
//! it until it has a row.
//!
//! The stems come from `build.rs`'s own list (`BUILT_STEMS`), not from a scan of `OUT_DIR`, which
//! it never clears. Every matcher of every row must match a built stem, so a removed kernel shows
//! even inside a row that still covers others.
//!
//! A broad [`Stem::Prefix`] (`add`, `mla`, `native_q4k`) absorbs any new kernel that shares it, so
//! the new kernel inherits that row's unit and descriptors without anyone looking at it. Nothing
//! here catches a wrong unit on such a kernel; the shader scan of plan 23 S5b does.

use crate::precision::{
    attn_f32, attn_flash, int8, ATTN_F32, ATTN_F32_Q, ATTN_FLASH, ATTN_SPLIT_F16, F32_LINEAR, FP8,
    INT8_FUSED, Q8_OUTLIER, Q8_PLAIN, Q8_ROW, Q8_TWO_CODE,
};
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
    /// The harness case that holds these kernels near their emulation.
    pub case: Option<&'static str>,
    /// Why there is no case: a gap names its sub-slice or backlog entry.
    pub reason: Option<&'static str>,
}

impl Row {
    fn matches(&self, stem: &str) -> bool {
        self.stems.iter().any(|s| s.matches(stem))
    }

    /// The row as a failure message names it: its position and first matcher.
    fn name(&self, index: usize) -> String {
        match self.stems.first() {
            Some(first) => format!("row {index} ({first:?}, ..)"),
            None => format!("row {index} (no stems)"),
        }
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
            Stem::Prefix("attn_qk"),
        ],
        unit: Some(ComputeUnit::Coopmat),
        allowed: &[ATTN_SPLIT_F16],
        narrow: &[Store::F16],
        case: None,
        reason: pending!("S5f"),
    },
    Row {
        stems: &[
            Stem::Exact("attn_pv"),
            Stem::Exact("attn_pv_warp"),
        ],
        unit: Some(ComputeUnit::Coopmat),
        allowed: &[ATTN_SPLIT_F16],
        narrow: &[],
        case: None,
        reason: pending!("S5f"),
    },
    Row {
        stems: &[
            Stem::Exact("attn_softmax"),
        ],
        unit: Some(ComputeUnit::Scalar),
        allowed: &[],
        narrow: &[Store::F16],
        case: None,
        reason: pending!("S5f"),
    },
    Row {
        stems: &[
            Stem::Prefix("attn_combine"),
            Stem::Exact("attn_flash_combine"),
            Stem::Exact("attn_pv_reduce"),
            Stem::Exact("attn_temp"),
        ],
        unit: Some(ComputeUnit::Scalar),
        allowed: &[],
        narrow: &[],
        case: None,
        reason: pending!("S5f"),
    },
    Row {
        stems: &[
            Stem::Exact("attn_live"),
        ],
        unit: None,
        allowed: &[],
        narrow: &[],
        case: None,
        reason: pending!("S5f"),
    },
    Row {
        stems: &[
            Stem::Prefix("attn_flash_partial_deq_"),
            Stem::Prefix("attn_flash_warp_deq_"),
        ],
        unit: Some(ComputeUnit::Coopmat),
        allowed: FLASH_INLINE,
        narrow: &[],
        case: None,
        reason: pending!("S5f"),
    },
    Row {
        stems: &[
            Stem::Prefix("attn_flash_own"),
            Stem::Prefix("attn_flash_partial_bm32"),
            Stem::Prefix("attn_flash_partial_stage"),
            Stem::Prefix("attn_flash_reg"),
            Stem::Prefix("attn_flash_warp_bm32"),
            Stem::Exact("attn_flash"),
            Stem::Exact("attn_flash_bm32"),
            Stem::Exact("attn_flash_cm2"),
            Stem::Exact("attn_flash_partial"),
            Stem::Exact("attn_flash_partial_bda"),
            Stem::Exact("attn_flash_sg"),
            Stem::Exact("attn_flash_warp"),
            Stem::Exact("attn_flash_warp_bda"),
        ],
        unit: Some(ComputeUnit::Coopmat),
        allowed: &[ATTN_FLASH],
        narrow: &[],
        case: None,
        reason: pending!("S5f"),
    },
    Row {
        stems: &[
            Stem::Prefix("attn_partial_ml_"),
        ],
        unit: Some(ComputeUnit::Fma),
        allowed: ATTN_INLINE,
        narrow: &[],
        case: None,
        reason: pending!("S5f"),
    },
    Row {
        stems: &[
            Stem::Prefix("attn_decode"),
            Stem::Prefix("attn_dsplit_"),
            Stem::Prefix("attn_ktile_"),
            Stem::Prefix("attn_kv"),
            Stem::Prefix("attn_nc_"),
            Stem::Prefix("attn_partial_dyn"),
            Stem::Prefix("attn_partial_dynac"),
            Stem::Prefix("attn_partial_kq8"),
            Stem::Prefix("attn_partial_mrows"),
            Stem::Prefix("attn_partial_nohd"),
            Stem::Prefix("attn_partial_q8"),
            Stem::Prefix("attn_partial_vq8"),
            Stem::Exact("attn_partial"),
            Stem::Exact("attn_partial_bda"),
        ],
        unit: Some(ComputeUnit::Fma),
        allowed: &[ATTN_F32],
        narrow: &[],
        case: None,
        reason: pending!("S5f"),
    },
    Row {
        stems: &[
            Stem::Prefix("mla"),
            Stem::Exact("attention"),
        ],
        unit: Some(ComputeUnit::Fma),
        allowed: &[ATTN_F32_Q],
        narrow: &[],
        case: None,
        reason: pending!("S5f"),
    },
    Row {
        stems: &[
            Stem::Prefix("lightning_"),
        ],
        unit: Some(ComputeUnit::Fma),
        allowed: &[],
        narrow: &[],
        case: None,
        reason: pending!("S5f", "lightning_indexer is declared neutral at its dispatch although it computes dot-product scores; whether it carries a Precision is open"),
    },
    Row {
        stems: &[
            Stem::Prefix("compress_"),
        ],
        unit: Some(ComputeUnit::Scalar),
        allowed: &[],
        narrow: &[],
        case: None,
        reason: pending!("S5f"),
    },
    Row {
        stems: &[
            Stem::Prefix("dequant_"),
        ],
        unit: Some(ComputeUnit::Scalar),
        allowed: &[],
        narrow: &[Store::F16],
        case: None,
        reason: pending!("S5f"),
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
        case: None,
        reason: pending!("S5f"),
    },
    Row {
        stems: &[
            Stem::Prefix("store_f16"),
        ],
        unit: Some(ComputeUnit::Scalar),
        allowed: &[],
        narrow: &[Store::F16],
        case: None,
        reason: pending!("S5f"),
    },
    Row {
        stems: &[
            Stem::Prefix("store_kv_bf16"),
        ],
        unit: Some(ComputeUnit::Scalar),
        allowed: &[],
        narrow: &[Store::Bf16],
        case: None,
        reason: pending!("S5f"),
    },
    Row {
        stems: &[
            Stem::Prefix("store_kv_f32"),
        ],
        unit: None,
        allowed: &[],
        narrow: &[],
        case: None,
        reason: pending!("S5f"),
    },
    Row {
        stems: &[
            Stem::Prefix("gemm_proj"),
        ],
        unit: Some(ComputeUnit::Coopmat),
        allowed: F16_EXACT,
        narrow: &[],
        case: None,
        reason: pending!("S5d"),
    },
    Row {
        stems: &[
            Stem::Prefix("gemm_coopmat_"),
            Stem::Exact("gemm_warp"),
        ],
        unit: Some(ComputeUnit::Coopmat),
        allowed: F16_EXACT,
        narrow: &[],
        case: None,
        reason: pending!("S5d", "no recorder dispatch declares these two; the descriptor is read from the shader"),
    },
    Row {
        stems: &[
            Stem::Prefix("native_gemm_pq1_"),
            Stem::Prefix("native_gemm_pq2_"),
            Stem::Prefix("native_gemm_ptq1_"),
            Stem::Prefix("native_gemm_q1_"),
            Stem::Prefix("native_gemm_q2_"),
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
        case: None,
        reason: pending!("S5d"),
    },
    Row {
        stems: &[Stem::Prefix("native_gemm_warp_f16_")],
        unit: Some(ComputeUnit::Coopmat),
        allowed: F16_EXACT,
        narrow: &[],
        case: None,
        reason: pending!("S5d"),
    },
    Row {
        stems: &[
            Stem::Prefix("native_gemm_warp_bf16_"),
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
        ],
        unit: Some(ComputeUnit::Coopmat),
        allowed: F16_STAGED,
        narrow: &[],
        case: None,
        reason: pending!("S5d"),
    },
    Row {
        stems: &[
            Stem::Prefix("native_gemm_fma_"),
            Stem::Prefix("native_gemm_kq_"),
        ],
        unit: Some(ComputeUnit::Fma),
        allowed: &[F32_LINEAR],
        narrow: &[],
        case: None,
        reason: pending!("S5d"),
    },
    Row {
        stems: &[
            Stem::Prefix("matmul_"),
        ],
        unit: Some(ComputeUnit::Fma),
        allowed: &[F32_LINEAR],
        narrow: &[],
        case: None,
        reason: pending!("S5d", "dispatched by Backend::matmul_f32, outside the recorder, so no dispatch tag declares it; the descriptor is read from the shader"),
    },
    Row {
        stems: &[
            Stem::Prefix("splitk_"),
        ],
        unit: None,
        allowed: &[],
        narrow: &[],
        case: None,
        reason: pending!("S5d"),
    },
    Row {
        stems: &[
            Stem::Prefix("native_f16_"),
            Stem::Exact("native_idm_f16_coopvec"),
        ],
        unit: Some(ComputeUnit::CoopVec),
        allowed: F16_EXACT,
        narrow: &[],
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
        case: None,
        reason: pending!("S5d", "the unit is read from the shader source (a bf16vec dot), not from a scan"),
    },
    Row {
        stems: &[
            Stem::Prefix("linear_"),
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
            Stem::Prefix("native_q6k"),
            Stem::Prefix("native_q8_"),
            Stem::Prefix("native_tq1_"),
            Stem::Prefix("native_tq2_"),
            Stem::Exact("native_bf16"),
            Stem::Exact("native_bf16_res"),
            Stem::Exact("native_idm_f16"),
            Stem::Exact("native_idm_f16_paged"),
            Stem::Exact("native_mrow_bf16"),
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
        case: None,
        reason: pending!("S5d"),
    },
    Row {
        stems: &[
            Stem::Prefix("e2b_"),
        ],
        unit: Some(ComputeUnit::Fma),
        allowed: &[F32_LINEAR],
        narrow: &[],
        case: None,
        reason: pending!("S5d"),
    },
    Row {
        stems: &[
            Stem::Prefix("native_gemm_dp4a_"),
        ],
        unit: Some(ComputeUnit::Dp4a),
        allowed: &[int8(Q8_PLAIN), int8(Q8_TWO_CODE)],
        narrow: &[],
        case: None,
        reason: pending!("S5e"),
    },
    Row {
        stems: &[
            Stem::Prefix("native_gemm_mmq_"),
        ],
        unit: Some(ComputeUnit::Dp4a),
        allowed: &[int8(Q8_PLAIN), int8(Q8_TWO_CODE), int8(Q8_OUTLIER)],
        narrow: &[],
        case: None,
        reason: pending!("S5e", "the allowed set is the union over the family: the two-code (_lo) and outlier (_hi) builds are not split out yet"),
    },
    Row {
        stems: &[
            Stem::Prefix("native_gemm_i8cm_q8_0_rowscale"),
        ],
        unit: Some(ComputeUnit::Int8Coopmat),
        allowed: &[int8(Q8_ROW)],
        narrow: &[],
        case: None,
        reason: pending!("S5e"),
    },
    Row {
        stems: &[
            Stem::Prefix("native_gemm_i8cm_iq4_"),
            Stem::Prefix("native_gemm_i8cm_q2_"),
            Stem::Prefix("native_gemm_i8cm_q2k_"),
            Stem::Prefix("native_gemm_i8cm_q3k_"),
            Stem::Prefix("native_gemm_i8cm_q4_"),
            Stem::Prefix("native_gemm_i8cm_q4k_"),
            Stem::Prefix("native_gemm_i8cm_q5k_"),
            Stem::Prefix("native_gemm_i8cm_q6k_"),
            Stem::Prefix("native_gemm_i8cm_q8_0_gfx12"),
            Stem::Prefix("native_gemm_i8cm_q8_0_l"),
            Stem::Prefix("native_gemm_i8cm_q8_0_m"),
            Stem::Exact("native_gemm_i8cm_q8_0"),
            Stem::Exact("native_gemm_i8cm_q8_0_streamed"),
        ],
        unit: Some(ComputeUnit::Int8Coopmat),
        allowed: &[int8(Q8_PLAIN)],
        narrow: &[],
        case: None,
        reason: pending!("S5e"),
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
        case: None,
        reason: pending!("S5e"),
    },
    Row {
        stems: &[
            Stem::Prefix("native_mmv_id_"),
            Stem::Prefix("native_mmv_iq4xs"),
            Stem::Prefix("native_mmv_mrow_iq4nl"),
            Stem::Prefix("native_mmv_mrow_iq4xs"),
            Stem::Prefix("native_mmv_mrow_q2_"),
            Stem::Prefix("native_mmv_mrow_q2k"),
            Stem::Prefix("native_mmv_mrow_q3k"),
            Stem::Prefix("native_mmv_mrow_q4_"),
            Stem::Prefix("native_mmv_mrow_q4k_o4_m4_packed_"),
            Stem::Prefix("native_mmv_mrow_q4k_o4_m4_res_packed_"),
            Stem::Prefix("native_mmv_mrow_q4k_o4_packed_"),
            Stem::Prefix("native_mmv_mrow_q5_"),
            Stem::Prefix("native_mmv_mrow_q5k"),
            Stem::Prefix("native_mmv_mrow_q8_"),
            Stem::Prefix("native_mmv_mw_"),
            Stem::Prefix("native_mmv_q2_"),
            Stem::Prefix("native_mmv_q4k"),
            Stem::Prefix("native_mmv_q6k"),
            Stem::Exact("native_mmv_mrow_q4k"),
            Stem::Exact("native_mmv_mrow_q4k_m16"),
            Stem::Exact("native_mmv_mrow_q4k_m4"),
            Stem::Exact("native_mmv_mrow_q4k_m4_res"),
            Stem::Exact("native_mmv_mrow_q4k_o4"),
            Stem::Exact("native_mmv_mrow_q4k_o4_m4"),
            Stem::Exact("native_mmv_mrow_q4k_o4_m4_res"),
            Stem::Exact("native_mmv_mrow_q6k"),
            Stem::Exact("native_mmv_mrow_q6k_m16"),
            Stem::Exact("native_mmv_mrow_q6k_m4"),
            Stem::Exact("native_mmv_mrow_q6k_m4_res"),
            Stem::Exact("native_mmv_mrow_q6k_o4"),
            Stem::Exact("native_mmv_mrow_q6k_o4_m4"),
            Stem::Exact("native_mmv_mrow_q6k_o4_m4_res"),
        ],
        unit: Some(ComputeUnit::Dp4a),
        allowed: &[int8(Q8_PLAIN)],
        narrow: &[],
        case: None,
        reason: pending!("S5e"),
    },
    Row {
        stems: &[
            Stem::Prefix("native_gemm_f8cm_"),
        ],
        unit: Some(ComputeUnit::Fp8Coopmat),
        allowed: &[FP8],
        narrow: &[],
        case: None,
        reason: pending!("S5e"),
    },
    Row {
        stems: &[
            Stem::Prefix("quant_q8"),
        ],
        unit: Some(ComputeUnit::Scalar),
        allowed: &[],
        narrow: &[Store::Int8, Store::F16],
        case: None,
        reason: pending!("S5e"),
    },
    Row {
        stems: &[
            Stem::Prefix("quant_f8_"),
            Stem::Prefix("repack_"),
        ],
        unit: Some(ComputeUnit::Scalar),
        allowed: &[],
        narrow: &[Store::Fp8],
        case: None,
        reason: pending!("S5e"),
    },
    Row {
        stems: &[
            Stem::Exact("rmsnorm_f16"),
        ],
        unit: Some(ComputeUnit::Scalar),
        allowed: &[],
        narrow: &[Store::F16],
        case: None,
        reason: pending!("S5g"),
    },
    Row {
        stems: &[
            Stem::Prefix("add"),
            Stem::Prefix("gelu_"),
            Stem::Prefix("head_"),
            Stem::Prefix("mul_"),
            Stem::Prefix("silu_"),
            Stem::Prefix("softmax"),
            Stem::Exact("hadamard"),
            Stem::Exact("layernorm"),
            Stem::Exact("rmsnorm"),
            Stem::Exact("rmsnorm_add"),
            Stem::Exact("rmsnorm_gate"),
            Stem::Exact("rmsnorm_nw"),
            Stem::Exact("rmsnorm_wide"),
            Stem::Exact("scale"),
            Stem::Exact("softcap"),
        ],
        unit: Some(ComputeUnit::Scalar),
        allowed: &[],
        narrow: &[],
        case: None,
        reason: pending!("S5g"),
    },
    Row {
        stems: &[
            Stem::Prefix("qk_"),
        ],
        unit: Some(ComputeUnit::Scalar),
        allowed: &[],
        narrow: &[Store::F16],
        case: None,
        reason: pending!("S5g"),
    },
    Row {
        stems: &[
            Stem::Prefix("rope_f16"),
        ],
        unit: Some(ComputeUnit::Scalar),
        allowed: &[],
        narrow: &[Store::F16],
        case: None,
        reason: pending!("S5g"),
    },
    Row {
        stems: &[
            Stem::Prefix("rope_angle_"),
            Stem::Prefix("rope_ff"),
            Stem::Exact("rope"),
            Stem::Exact("rope_back"),
            Stem::Exact("rope_neox"),
        ],
        unit: Some(ComputeUnit::Scalar),
        allowed: &[],
        narrow: &[],
        case: None,
        reason: pending!("S5g"),
    },
    Row {
        stems: &[
            Stem::Prefix("argmax"),
            Stem::Prefix("dg_"),
            Stem::Prefix("embed_"),
            Stem::Prefix("sample_"),
            Stem::Prefix("topk_"),
        ],
        unit: Some(ComputeUnit::Scalar),
        allowed: &[],
        narrow: &[],
        case: None,
        reason: pending!("S5g"),
    },
    Row {
        stems: &[
            Stem::Prefix("copy_"),
            Stem::Prefix("gather_"),
            Stem::Prefix("id_"),
            Stem::Prefix("params_"),
        ],
        unit: None,
        allowed: &[],
        narrow: &[],
        case: None,
        reason: pending!("S5g"),
    },
    Row {
        stems: &[
            Stem::Prefix("hyper_"),
        ],
        unit: Some(ComputeUnit::Scalar),
        allowed: &[],
        narrow: &[],
        case: None,
        reason: pending!("S5g", "these multiply streams but declare no Precision at their dispatch"),
    },
    Row {
        stems: &[
            Stem::Prefix("moe_"),
        ],
        unit: Some(ComputeUnit::Scalar),
        allowed: &[],
        narrow: &[],
        case: None,
        reason: pending!("S5h"),
    },
    Row {
        stems: &[
            Stem::Prefix("exl3_dequant_"),
        ],
        unit: Some(ComputeUnit::Scalar),
        allowed: &[],
        narrow: &[Store::F16],
        case: None,
        reason: pending!("S5h"),
    },
    Row {
        stems: &[
            Stem::Prefix("exl3_mmv_"),
        ],
        unit: Some(ComputeUnit::Fma),
        allowed: &[F32_LINEAR],
        narrow: &[],
        case: None,
        reason: pending!("S5h"),
    },
    Row {
        stems: &[
            Stem::Exact("deltanet_prep"),
        ],
        unit: Some(ComputeUnit::Coopmat),
        allowed: &[],
        narrow: &[],
        case: None,
        reason: pending!("S5h", "multiplies on cooperative matrices but declares no Precision at its dispatch; the allowed set stays empty until S5h decides it"),
    },
    Row {
        stems: &[
            Stem::Prefix("conv1d_"),
            Stem::Prefix("deltanet_gates"),
            Stem::Prefix("shortconv"),
            Stem::Exact("deltanet"),
            Stem::Exact("deltanet_chunked"),
            Stem::Exact("deltanet_norm"),
            Stem::Exact("deltanet_scan"),
            Stem::Exact("deltanet_seq"),
            Stem::Exact("deltanet_strided"),
        ],
        unit: Some(ComputeUnit::Scalar),
        allowed: &[],
        narrow: &[],
        case: None,
        reason: pending!("S5h"),
    },
    Row {
        stems: &[
            Stem::Prefix("coopmat_"),
        ],
        unit: Some(ComputeUnit::Int8Coopmat),
        allowed: &[],
        narrow: &[],
        case: None,
        reason: Some("a diagnostic probe, not dispatched by a model run; no per-kernel case planned"),
    },
    Row {
        stems: &[
            Stem::Prefix("bw_"),
            Stem::Prefix("wave64_"),
        ],
        unit: None,
        allowed: &[],
        narrow: &[],
        case: None,
        reason: Some("a diagnostic probe, not dispatched by a model run; no per-kernel case planned"),
    },
];

// Every output stem `build.rs` was asked to write, from its `builds` list (the file it generates
// beside `shader_fingerprint.rs`), so a stale `.spv` left in `OUT_DIR` by a removed kernel
// cannot stand in for one.
include!(concat!(env!("OUT_DIR"), "/built_stems.rs"));

/// Every way `table` fails to describe `stems`, each as one message that lists what is wrong.
/// Empty when the table is complete and consistent.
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

#[cfg(test)]
mod tests {
    use super::*;

    /// A row of `stems` with a reason, the rest empty.
    fn row(stems: &'static [Stem]) -> Row {
        Row {
            stems,
            unit: None,
            allowed: &[],
            narrow: &[],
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
    /// every row has a case or a reason, never both or neither. A kernel added to `build.rs`
    /// fails here until it has a row saying what it computes in.
    #[test]
    fn every_built_kernel_has_a_row() {
        let problems = check(TABLE, BUILT_STEMS);
        assert!(problems.is_empty(), "{}", problems.join("\n"));
    }
}
