//! What a kernel declares itself in: the phase, op role and part it ran, the data types and
//! roundings of its arithmetic, and the roundings it wrote.

#[cfg(doc)]
use super::{DispatchTag, Inconsistent, PhaseMath};
use crate::DType;

/// The part of a run a forward belongs to: the batched prefill of the prompt, the per-token
/// forwards after it, or a block-diffusion model's canvas denoise steps. A model whose prompt
/// takes no batched prefill feeds it through per-token forwards, which are [`Phase::Decode`]
/// here.
#[derive(
    Clone, Copy, Debug, PartialEq, Eq, Hash, PartialOrd, Ord, serde::Serialize, serde::Deserialize,
)]
pub enum Phase {
    Prefill,
    Decode,
    /// A forward over a canvas (DiffusionGemma): its batched kernels are neither the prompt's
    /// nor the per-token ones.
    Denoise,
}

impl Phase {
    /// Every phase, in the order a run first reaches them.
    pub const ALL: [Self; 3] = [Self::Prefill, Self::Decode, Self::Denoise];

    /// The name the precision report and `infr tune check --json` give the phase.
    pub const fn name(self) -> &'static str {
        match self {
            Self::Prefill => "prefill",
            Self::Decode => "decode",
            Self::Denoise => "denoise",
        }
    }
}

/// The kind of graph op a dispatch was recorded for. Only these ops are tagged: the rest (norms,
/// RoPE, activations, residual adds, sampling) do no matrix or attention arithmetic.
#[derive(
    Clone, Copy, Debug, PartialEq, Eq, Hash, PartialOrd, Ord, serde::Serialize, serde::Deserialize,
)]
pub enum OpRole {
    /// A projection: a dense Linear, or a routed-expert FFN's expert GEMMs.
    Linear,
    /// A routed-expert FFN's router projection (`Op::MoeRoute`, or [`Part::Router`] of
    /// `Op::MoeFfn`).
    Router,
    /// Attention over the KV cache (multi-head, or multi-head latent).
    Attention,
    /// A store into the KV cache: no arithmetic of interest, tagged for the cache's format.
    KvWrite,
}

/// How an int8 kernel's activations were quantized. Every Vulkan activation quantizer works on
/// 32-element blocks or whole rows; the CPU's 256-element blocks have no GPU kernel.
#[derive(
    Clone, Copy, Debug, PartialEq, Eq, Hash, PartialOrd, Ord, serde::Serialize, serde::Deserialize,
)]
pub enum Int8Act {
    /// 32-element blocks, one scale each.
    Block32,
    /// 32-element blocks where a block's largest activation, when it stands far above the rest,
    /// keeps its remainder beside the block (the outlier quantizer, `quant_q8.experts_hi`).
    Block32Outlier,
    /// 32-element blocks with a second code holding each element's rounding remainder.
    Block32TwoCode,
    /// One scale per row (`kernels.vulkan.i8_row_scale`).
    Row,
}

/// The data type one dispatch computed its arithmetic in.
#[derive(
    Clone, Copy, Debug, PartialEq, Eq, Hash, PartialOrd, Ord, serde::Serialize, serde::Deserialize,
)]
pub enum Math {
    /// f32 arithmetic and accumulation, the activations not rounded on their way in. A weight
    /// stored narrower and widened exactly to f32 (a dequantized block, an f16 weight) counts
    /// here. Attention here reads an f16 Q, as every attention kernel but MLA's does, and its KV
    /// cache in its storage format: those roundings are the attention's inputs, which its
    /// [`Precision`] declares, not this tag's.
    F32,
    /// f16 operands, f32 accumulation: the cooperative-matrix kernels, which round the
    /// activations (and, in attention, the scores or probabilities) to f16.
    F16Operand,
    /// bf16 operands, f32 accumulation: the bf16 cooperative-matrix GEMM.
    Bf16Operand,
    /// Activations quantized to int8, integer dot products.
    Int8(Int8Act),
    /// FP8 operands.
    Fp8,
}

/// The coarseness class of a [`Math`], in increasing order: a phase's effective class is the
/// greatest one it ran. bf16 sits past f16 (fewer mantissa bits) and FP8 past int8 until a
/// simulation of each says where it belongs.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub enum MathClass {
    F32,
    F16Operand,
    Bf16Operand,
    Int8,
    Fp8,
}

impl Math {
    pub fn class(self) -> MathClass {
        match self {
            Self::F32 => MathClass::F32,
            Self::F16Operand => MathClass::F16Operand,
            Self::Bf16Operand => MathClass::Bf16Operand,
            Self::Int8(_) => MathClass::Int8,
            Self::Fp8 => MathClass::Fp8,
        }
    }
}

impl std::fmt::Display for Math {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(match self {
            Self::F32 => "F32",
            Self::F16Operand => "F16-operand",
            Self::Bf16Operand => "BF16-operand",
            Self::Int8(Int8Act::Block32) => "Int8/b32",
            Self::Int8(Int8Act::Block32Outlier) => "Int8/b32-outlier",
            Self::Int8(Int8Act::Block32TwoCode) => "Int8/b32-two-code",
            Self::Int8(Int8Act::Row) => "Int8/row",
            Self::Fp8 => "FP8",
        })
    }
}

impl std::fmt::Display for MathClass {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(match self {
            Self::F32 => "F32",
            Self::F16Operand => "F16-operand",
            Self::Bf16Operand => "BF16-operand",
            Self::Int8 => "Int8",
            Self::Fp8 => "FP8",
        })
    }
}

// ─── the per-op precision descriptor ───────────────────────────────────────────────────────

/// How a value was rounded on its way into a kernel's arithmetic, or on its way out to memory.
#[derive(
    Clone, Copy, Debug, PartialEq, Eq, Hash, PartialOrd, Ord, serde::Serialize, serde::Deserialize,
)]
pub enum Round {
    /// Kept in f32.
    None,
    /// Rounded to IEEE binary16.
    F16,
    /// Rounded to bfloat16.
    Bf16,
    /// Scaled by 2^15, rounded to IEEE binary16 and scaled back: binary16's precision with its
    /// range moved down, for a value of at most 1. Its smallest normal value is 2^-29, where
    /// [`Self::F16`]'s is 2^-14; from about 2 on it holds only infinity (`attn_flash_cm8`'s
    /// probabilities).
    F16Exp15,
}

/// The elements one int8 activation scale covers.
#[derive(
    Clone, Copy, Debug, PartialEq, Eq, Hash, PartialOrd, Ord, serde::Serialize, serde::Deserialize,
)]
pub enum Int8Block {
    /// 32 consecutive elements of a row, each block with its scale and the integer sum of its
    /// codes.
    B32,
    /// A whole row, one scale and no sum.
    Row,
}

/// Which int8 activation quantizer ran.
#[derive(
    Clone, Copy, Debug, PartialEq, Eq, Hash, PartialOrd, Ord, serde::Serialize, serde::Deserialize,
)]
pub enum Int8Variant {
    /// One code per element, rounded against the f32 scale `amax / 127`; the scale is then stored
    /// in the [`ScaleType`].
    Plain,
    /// [`Int8Variant::Plain`], except that a block whose largest magnitude stands far above the
    /// rest quantizes the rest on their own scale, rounded up to a value f16 holds, and keeps the
    /// largest element's remainder beside the block (`quant_q8.experts_hi`).
    Outlier,
    /// The scale rounded up to a value f16 holds before the first code rounds against it, and a
    /// second code holding each element's remainder (`gemm.mmq_lo`).
    TwoCode,
}

/// The type an activation scale is stored in; a block's sum is stored as the integer sum of its
/// codes.
#[derive(
    Clone, Copy, Debug, PartialEq, Eq, Hash, PartialOrd, Ord, serde::Serialize, serde::Deserialize,
)]
pub enum ScaleType {
    F16,
    /// Kept in f32: a quantizer fused into its GEMV, whose scales never leave registers.
    F32,
}

/// How an int8 quantizer rounds a scaled element to its code.
#[derive(
    Clone, Copy, Debug, PartialEq, Eq, Hash, PartialOrd, Ord, serde::Serialize, serde::Deserialize,
)]
pub enum QRound {
    /// To nearest, ties to even, then clamped to ±127.
    TiesEven,
}

/// An int8 activation quantizer, as the emulation must reproduce it.
#[derive(
    Clone, Copy, Debug, PartialEq, Eq, Hash, PartialOrd, Ord, serde::Serialize, serde::Deserialize,
)]
pub struct Int8Quant {
    pub block: Int8Block,
    pub variant: Int8Variant,
    pub scale: ScaleType,
    pub rounding: QRound,
}

impl Int8Quant {
    /// The report's coarser name for this quantizer.
    pub fn act(self) -> Int8Act {
        match (self.block, self.variant) {
            (Int8Block::Row, _) => Int8Act::Row,
            (Int8Block::B32, Int8Variant::Plain) => Int8Act::Block32,
            (Int8Block::B32, Int8Variant::Outlier) => Int8Act::Block32Outlier,
            (Int8Block::B32, Int8Variant::TwoCode) => Int8Act::Block32TwoCode,
        }
    }
}

/// What a Linear's activations were rounded to before its arithmetic.
#[derive(
    Clone, Copy, Debug, PartialEq, Eq, Hash, PartialOrd, Ord, serde::Serialize, serde::Deserialize,
)]
pub enum Act {
    F32,
    F16,
    /// Rounded to f16 per row after scaling each row by `2^-e` (`e = 0` when every element's
    /// magnitude is at most `65504.0` or non-finite, else `floor(log2(amax)) - 14`), undone by
    /// multiplying the row's result by `2^e`.
    F16RowScaled,
    Bf16,
    /// Quantized to int8. `fused`: by the GEMV itself, in registers, rather than by a quantizer
    /// dispatch whose output the GEMM reads.
    Int8 {
        quant: Int8Quant,
        fused: bool,
    },
    /// Scaled per row into FP8 (E4M3).
    Fp8,
}

/// What a Linear's weights were turned into for its arithmetic.
#[derive(
    Clone, Copy, Debug, PartialEq, Eq, Hash, PartialOrd, Ord, serde::Serialize, serde::Deserialize,
)]
pub enum Weight {
    /// Stored and read strictly as f32 (no dequantization or widening): the weight the graph
    /// declares is F32, as the model file stores it. A kernel declares this only over such a
    /// weight; one over a quantized or narrower weight it decodes to f32 declares
    /// [`Weight::Widened`]. Vulkan's precision log holds every dispatch declaring it to the
    /// weight its op's part reads in the graph, and files one over a non-F32 weight as
    /// [`Inconsistent`] (with [`Inconsistent::weight`]); no other backend records a precision.
    F32,
    /// Decoded to f32 exactly (a quantized block, an f16 or bf16 weight).
    Widened,
    /// Decoded and stored as f16; `exact` when the weight is f16 already.
    F16 { exact: bool },
    /// Decoded and stored as bf16; `exact` when the weight is bf16 already.
    Bf16 { exact: bool },
    /// The quantized format's integer codes, multiplied by integer dot products; `min` says where
    /// the kernel takes the activation sum a min-carrying format's minimum multiplies.
    Int8Codes { min: MinSum },
    /// Decoded and stored as FP8 (E4M3).
    Fp8,
}

impl Weight {
    /// A weight of format `dt` staged as f16.
    pub fn f16_from(dt: DType) -> Self {
        Self::F16 {
            exact: dt == DType::F16,
        }
    }

    /// A weight of format `dt` staged as bf16.
    pub fn bf16_from(dt: DType) -> Self {
        Self::Bf16 {
            exact: dt == DType::Bf16,
        }
    }
}

/// Where an int8 kernel takes the activation sum a weight's minimum multiplies. A weight
/// decoded as `(d·sc)·code + min` adds `min·Σx` per block of its minimum; a kernel either reads
/// that `Σx` as its quantizer stored it or takes it from the activations' codes, which is the sum
/// of the activations as decoded. A declaration of the kernel, whatever format it runs on; only a
/// format with a minimum per 32-element block (Q4_K, Q5_K, Q4_1, Q5_1) has the term. The stored
/// sum is the sum of the codes the quantizer wrote, so for a plain block it is the decoded sum
/// exactly, and the two declarations change no output (`int8_min_sum_parity`); beside an
/// outlier's remainder or the second codes' sum they can differ by f32 rounding.
#[derive(
    Clone, Copy, Debug, PartialEq, Eq, Hash, PartialOrd, Ord, serde::Serialize, serde::Deserialize,
)]
pub enum MinSum {
    /// The activations' own sum, as decoded: a kernel that sums the codes, or reads no sum.
    None,
    /// The quantizer's stored block sum (`sact`, and an outlier's remainder or the second codes'
    /// `slo` beside it).
    Stored,
}

/// What a kernel accumulates its products in.
#[derive(
    Clone, Copy, Debug, PartialEq, Eq, Hash, PartialOrd, Ord, serde::Serialize, serde::Deserialize,
)]
pub enum Acc {
    F32,
    /// Integer dot products within a block, scaled into an f32 sum.
    I32,
}

/// How an attention kernel reads the K or V it is bound to.
#[derive(
    Clone, Copy, Debug, PartialEq, Eq, Hash, PartialOrd, Ord, serde::Serialize, serde::Deserialize,
)]
pub enum KvRead {
    /// Decoded to f32 exactly from the format it is stored in: the cache, or the f16 scratch a
    /// dequantize dispatch of the same op wrote ([`Rounds::KvDequantF16`]).
    Stored,
    /// Decoded from a quantized cache and rounded to f16 in registers, as the dequantize
    /// prepass would have stored it.
    F16Inline,
}

/// The precision a kernel of matrix or attention arithmetic computes in: what it rounds its
/// inputs to, what it accumulates in, and what it rounds between its stages.
#[derive(
    Clone, Copy, Debug, PartialEq, Eq, Hash, PartialOrd, Ord, serde::Serialize, serde::Deserialize,
)]
pub enum Precision {
    Linear {
        act: Act,
        weight: Weight,
        acc: Acc,
    },
    Attention {
        /// What Q arrives as (the RoPE that writes it rounds it to f16 for every kernel but MLA).
        q: Round,
        k: KvRead,
        v: KvRead,
        /// The scores, where they are stored between Q·Kᵀ and the softmax.
        s: Round,
        /// The probabilities, where they are stored or fed to P·V.
        p: Round,
        acc: Acc,
        /// Q is multiplied by the score scale and rounded to f16 again before Q·Kᵀ (`attn_qk`,
        /// `attn_qk_warp`), so the scores carry no later scale.
        q_scaled: bool,
        /// The keys per block of an online softmax: the kernel rounds `p` against the running
        /// max of each block of this many keys, and sums the row over the unrounded
        /// probabilities (the flash kernels, `attn_flash_softmax.glsl`). `None` for a kernel
        /// whose softmax covers a row at once.
        kv_tile: Option<u32>,
        /// Those blocks lie on multiples of `kv_tile` key positions, whatever the row's first
        /// key, instead of starting at key 0 of a causal row. It is what lets a kernel declare
        /// `kv_tile` on a sliding-window mask: without it the emulation refuses one, since it
        /// would not know where the kernel's blocks begin. False without a `kv_tile`.
        kv_tile_aligned: bool,
    },
}

impl Precision {
    /// Whether this precision is a Linear over f32 activations and native f32 weights,
    /// accumulated in f32: the only precision a router row may allow, and the only one
    /// [`PhaseMath::mixed`] exempts ([`DispatchTag::is_router_exempt`],
    /// [`DispatchTag::is_f32_weight_exempt`]).
    pub fn is_f32_linear(self) -> bool {
        matches!(
            self,
            Self::Linear {
                act: Act::F32,
                weight: Weight::F32,
                acc: Acc::F32,
            }
        )
    }

    /// The data type the report files this precision under.
    pub fn math(self) -> Math {
        match self {
            Self::Linear { act, .. } => match act {
                Act::F32 => Math::F32,
                Act::F16 | Act::F16RowScaled => Math::F16Operand,
                Act::Bf16 => Math::Bf16Operand,
                Act::Int8 { quant, .. } => Math::Int8(quant.act()),
                Act::Fp8 => Math::Fp8,
            },
            Self::Attention { s, p, .. } => {
                if s == Round::None && p == Round::None {
                    Math::F32
                } else {
                    Math::F16Operand
                }
            }
        }
    }

    /// `read`, written by an earlier dispatch into a buffer this dispatch reads, is what this
    /// precision says its inputs went through. A dispatch can only be checked against the
    /// roundings that name what their reader must declare; the others pass.
    pub fn accepts(self, read: Rounds) -> bool {
        match (read, self) {
            (Rounds::ActInt8(q), Self::Linear { act, .. }) => {
                act == Act::Int8 {
                    quant: q,
                    fused: false,
                }
            }
            (Rounds::ActFp8, Self::Linear { act, .. }) => act == Act::Fp8,
            (Rounds::ActF16RowScaled, Self::Linear { act, .. }) => act == Act::F16RowScaled,
            (Rounds::WeightFp8, Self::Linear { weight, .. }) => weight == Weight::Fp8,
            (Rounds::F16, Self::Linear { act, .. }) => act == Act::F16,
            (Rounds::Bf16, Self::Linear { act, .. }) => act == Act::Bf16,
            (Rounds::ProbsF16, Self::Attention { p, .. }) => p == Round::F16,
            (Rounds::KvDequantF16, Self::Attention { k, v, .. }) => {
                k == KvRead::Stored && v == KvRead::Stored
            }
            (
                Rounds::ActInt8(_) | Rounds::ActFp8 | Rounds::ActF16RowScaled | Rounds::WeightFp8,
                Self::Attention { .. },
            )
            | (Rounds::ProbsF16 | Rounds::KvDequantF16, Self::Linear { .. }) => false,
            (Rounds::F16 | Rounds::Bf16 | Rounds::Kv { .. }, _) => true,
        }
    }

    /// The rounding this precision says a dispatch before it wrote into one of its inputs, which
    /// it cannot have run without: the quantizer of a non-fused int8 or an FP8 GEMM.
    pub fn needs(self) -> Option<fn(Rounds) -> bool> {
        match self {
            Self::Linear {
                act: Act::Int8 { fused: false, .. },
                ..
            } => Some(|r| matches!(r, Rounds::ActInt8(_))),
            Self::Linear { act: Act::Fp8, .. } => Some(|r| r == Rounds::ActFp8),
            _ => None,
        }
    }
}

/// A dispatch that does no matrix or attention arithmetic of its own but rounds what it writes,
/// which a later dispatch reads.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, serde::Serialize, serde::Deserialize)]
pub enum Rounds {
    /// Activations quantized to int8 codes, scales and sums.
    ActInt8(Int8Quant),
    /// Activations scaled per row into FP8.
    ActFp8,
    /// Activations scaled per row by a power of two into f16.
    ActF16RowScaled,
    /// A Q8_0 weight repacked into FP8.
    WeightFp8,
    /// f32 values stored as f16: a cast, RoPE or a norm writing f16.
    F16,
    /// f32 values stored as bf16: a cast writing bf16.
    Bf16,
    /// Values stored into the KV cache in its format `dst` from a source rounded to `src`.
    Kv { src: Round, dst: DType },
    /// A quantized KV cache expanded into an f16 scratch for attention to read.
    KvDequantF16,
    /// Attention probabilities stored as f16 between the softmax and P·V.
    ProbsF16,
}

/// A part of an op that runs more than one projection: a routed-expert FFN's router and its
/// expert GEMMs. Every other op is [`Part::Whole`].
#[derive(
    Clone,
    Copy,
    Debug,
    Default,
    PartialEq,
    Eq,
    Hash,
    PartialOrd,
    Ord,
    serde::Serialize,
    serde::Deserialize,
)]
pub enum Part {
    #[default]
    Whole,
    Router,
    /// The experts' gate and up projections, which read the op's input.
    ExpertsGateUp,
    /// The experts' down projection, which reads their activations.
    ExpertsDown,
}
