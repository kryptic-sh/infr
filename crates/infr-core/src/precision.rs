//! The precision report: the precision each GPU dispatch computed its matrix and attention
//! arithmetic in, and what each dispatch that only rounds wrote, gathered per phase and per graph
//! op of a run (`docs/testing/gpu-tolerance.md`, "The precision report").
//!
//! A backend tags a dispatch where it chooses the kernel, never from the kernel's name after the
//! fact, with its [`Precision`](crate::precision::Precision) or its
//! [`Rounds`](crate::precision::Rounds), the op's index and its [`Part`](crate::precision::Part), and
//! keeps one [`DispatchTag`](crate::precision::DispatchTag) per distinct kind it saw, beside the
//! dispatches it found [`Inconsistent`](crate::precision::Inconsistent) with what wrote their
//! inputs. [`PrecisionReport::from_tags`](crate::precision::PrecisionReport::from_tags) folds those into
//! each phase's set of data types, the phase's effective class (the coarsest arithmetic it ran),
//! whether its Linears mixed data types, each op's precisions
//! ([`PhaseMath::ops`](crate::precision::PhaseMath::ops)), what each forward ran of an op whose
//! forwards filed it differently ([`PhaseMath::forwards`](crate::precision::PhaseMath::forwards)),
//! how many forwards of each graph ran
//! ([`PhaseMath::graph_forwards`](crate::precision::PhaseMath::graph_forwards)) and the ops whose
//! kernels declared two precisions in one forward
//! ([`PrecisionReport::conflicts`](crate::precision::PrecisionReport::conflicts)).
//! The report changes no verdict: it says what a run computed in, so that bounds can follow the
//! data type (plan 23).

use crate::emulate::order::ReduceOrder;
use crate::graph::{Graph, Op};
use crate::DType;
use std::collections::BTreeMap;

mod dispatches;
pub use dispatches::{DispatchCounts, DispatchSite, UnplacedSite};

/// The part of a run a forward belongs to: the batched prefill of the prompt, or the per-token
/// forwards after it. A model whose prompt takes no batched prefill feeds it through per-token
/// forwards, which are [`Phase::Decode`] here.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub enum Phase {
    Prefill,
    Decode,
}

/// The kind of graph op a dispatch was recorded for. Only these ops are tagged: the rest (norms,
/// RoPE, activations, residual adds, sampling) do no matrix or attention arithmetic.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, PartialOrd, Ord)]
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
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, PartialOrd, Ord)]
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
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, PartialOrd, Ord)]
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
            Math::F32 => MathClass::F32,
            Math::F16Operand => MathClass::F16Operand,
            Math::Bf16Operand => MathClass::Bf16Operand,
            Math::Int8(_) => MathClass::Int8,
            Math::Fp8 => MathClass::Fp8,
        }
    }
}

impl std::fmt::Display for Math {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(match self {
            Math::F32 => "F32",
            Math::F16Operand => "F16-operand",
            Math::Bf16Operand => "BF16-operand",
            Math::Int8(Int8Act::Block32) => "Int8/b32",
            Math::Int8(Int8Act::Block32Outlier) => "Int8/b32-outlier",
            Math::Int8(Int8Act::Block32TwoCode) => "Int8/b32-two-code",
            Math::Int8(Int8Act::Row) => "Int8/row",
            Math::Fp8 => "FP8",
        })
    }
}

impl std::fmt::Display for MathClass {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(match self {
            MathClass::F32 => "F32",
            MathClass::F16Operand => "F16-operand",
            MathClass::Bf16Operand => "BF16-operand",
            MathClass::Int8 => "Int8",
            MathClass::Fp8 => "FP8",
        })
    }
}

// ─── the per-op precision descriptor (plan 23 S2) ──────────────────────────────────────────

/// How a value was rounded on its way into a kernel's arithmetic, or on its way out to memory.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub enum Round {
    /// Kept in f32.
    None,
    /// Rounded to IEEE binary16.
    F16,
    /// Rounded to bfloat16.
    Bf16,
}

/// The elements one int8 activation scale covers.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub enum Int8Block {
    /// 32 consecutive elements of a row, each block with its scale and the f16 sum of its
    /// dequantized elements.
    B32,
    /// A whole row, one scale and no sum.
    Row,
}

/// Which int8 activation quantizer ran.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, PartialOrd, Ord)]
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

/// The type an activation scale (and a block's sum) is stored in.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub enum ScaleType {
    F16,
    /// Kept in f32: a quantizer fused into its GEMV, whose scales never leave registers.
    F32,
}

/// How an int8 quantizer rounds a scaled element to its code.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub enum QRound {
    /// To nearest, ties to even, then clamped to ±127.
    TiesEven,
}

/// An int8 activation quantizer, as the emulation must reproduce it.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, PartialOrd, Ord)]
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
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub enum Act {
    F32,
    F16,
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
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, PartialOrd, Ord)]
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
    pub fn f16_from(dt: DType) -> Weight {
        Weight::F16 {
            exact: dt == DType::F16,
        }
    }

    /// A weight of format `dt` staged as bf16.
    pub fn bf16_from(dt: DType) -> Weight {
        Weight::Bf16 {
            exact: dt == DType::Bf16,
        }
    }
}

/// Where an int8 kernel takes the activation sum a weight's minimum multiplies. A weight
/// decoded as `(d·sc)·code + min` adds `min·Σx` per block of its minimum; a kernel either reads
/// that `Σx` as its quantizer stored it or takes it from the activations' codes, which is the sum
/// of the activations as decoded. A declaration of the kernel, whatever format it runs on: only a
/// format with a minimum per 32-element block (Q4_K, Q5_K, Q4_1, Q5_1) has a term it changes.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub enum MinSum {
    /// The activations' own sum, as decoded: a kernel that sums the codes, or reads no sum.
    None,
    /// The quantizer's stored block sum (`sact`, and an outlier's remainder or the second codes'
    /// `slo` beside it).
    Stored,
}

/// What a kernel accumulates its products in.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub enum Acc {
    F32,
    /// Integer dot products within a block, scaled into an f32 sum.
    I32,
}

/// How an attention kernel reads the K or V it is bound to.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, PartialOrd, Ord)]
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
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, PartialOrd, Ord)]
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
            Precision::Linear {
                act: Act::F32,
                weight: Weight::F32,
                acc: Acc::F32,
            }
        )
    }

    /// The data type the report files this precision under.
    pub fn math(self) -> Math {
        match self {
            Precision::Linear { act, .. } => match act {
                Act::F32 => Math::F32,
                Act::F16 => Math::F16Operand,
                Act::Bf16 => Math::Bf16Operand,
                Act::Int8 { quant, .. } => Math::Int8(quant.act()),
                Act::Fp8 => Math::Fp8,
            },
            Precision::Attention { s, p, .. } => {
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
            (Rounds::ActInt8(q), Precision::Linear { act, .. }) => {
                act == Act::Int8 {
                    quant: q,
                    fused: false,
                }
            }
            (Rounds::ActFp8, Precision::Linear { act, .. }) => act == Act::Fp8,
            (Rounds::WeightFp8, Precision::Linear { weight, .. }) => weight == Weight::Fp8,
            (Rounds::F16, Precision::Linear { act, .. }) => act == Act::F16,
            (Rounds::ProbsF16, Precision::Attention { p, .. }) => p == Round::F16,
            (Rounds::KvDequantF16, Precision::Attention { k, v, .. }) => {
                k == KvRead::Stored && v == KvRead::Stored
            }
            (
                Rounds::ActInt8(_) | Rounds::ActFp8 | Rounds::WeightFp8,
                Precision::Attention { .. },
            )
            | (Rounds::ProbsF16 | Rounds::KvDequantF16, Precision::Linear { .. }) => false,
            (Rounds::F16 | Rounds::Kv { .. }, _) => true,
        }
    }

    /// The rounding this precision says a dispatch before it wrote into one of its inputs, which
    /// it cannot have run without: the quantizer of a non-fused int8 or an FP8 GEMM.
    pub fn needs(self) -> Option<fn(Rounds) -> bool> {
        match self {
            Precision::Linear {
                act: Act::Int8 { fused: false, .. },
                ..
            } => Some(|r| matches!(r, Rounds::ActInt8(_))),
            Precision::Linear { act: Act::Fp8, .. } => Some(|r| r == Rounds::ActFp8),
            _ => None,
        }
    }
}

/// A dispatch that does no matrix or attention arithmetic of its own but rounds what it writes,
/// which a later dispatch reads.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Rounds {
    /// Activations quantized to int8 codes, scales and sums.
    ActInt8(Int8Quant),
    /// Activations scaled per row into FP8.
    ActFp8,
    /// A Q8_0 weight repacked into FP8.
    WeightFp8,
    /// f32 values stored as f16: a cast, RoPE or a norm writing f16.
    F16,
    /// Values stored into the KV cache in its format `dst` from a source rounded to `src`.
    Kv { src: Round, dst: DType },
    /// A quantized KV cache expanded into an f16 scratch for attention to read.
    KvDequantF16,
    /// Attention probabilities stored as f16 between the softmax and P·V.
    ProbsF16,
}

/// A part of an op that runs more than one projection: a routed-expert FFN's router and its
/// expert GEMMs. Every other op is [`Part::Whole`].
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub enum Part {
    #[default]
    Whole,
    Router,
    /// The experts' gate and up projections, which read the op's input.
    ExpertsGateUp,
    /// The experts' down projection, which reads their activations.
    ExpertsDown,
}

/// The identity the precision report gives `graph`: whether it is an MTP verify forward
/// ([`Graph::mtp_verify`](crate::graph::Graph::mtp_verify), which lowers the trunk's ops through
/// other kernels), its op count and each op's kind, in order. Trailing host-readback
/// [`Op::Copy`] ops whose destination is a [`TensorKind::Output`](crate::graph::TensorKind::Output)
/// are trimmed before hashing: a discrete GPU with staged device-local logits appends such a copy
/// on host-sampled steps while direct-placement backends (including
/// `CpuBackend::reference_emulating`) omit it, and a trailing readback copy never alters any
/// compute op or any classified op's index. The graphs of one forward shape (the chunks of a
/// prefill, the decode graph each token) share it; a verify forward, or a graph of other ops, does
/// not. Stable within one build.
pub fn graph_id(graph: &crate::graph::Graph) -> u64 {
    use crate::graph::TensorKind;
    use std::hash::{Hash, Hasher};
    let mut end = graph.ops.len();
    while let Some(Op::Copy { dst, .. }) = end.checked_sub(1).and_then(|i| graph.ops.get(i)) {
        if !graph
            .tensors
            .get(dst.0 as usize)
            .is_some_and(|t| t.kind == TensorKind::Output)
        {
            break;
        }
        end -= 1;
    }
    let ops = &graph.ops[..end];
    let mut h = std::hash::DefaultHasher::new();
    graph.mtp_verify.hash(&mut h);
    ops.len().hash(&mut h);
    for op in ops {
        std::mem::discriminant(op).hash(&mut h);
    }
    h.finish()
}

/// The role, name and KV formats of `op` as the precision report files it, or `None` for an op that
/// is neither a projection nor
/// attention over the KV cache, whose dispatches are not filed: norms, RoPE, activations,
/// residual adds, sampling; the recurrent ops (DeltaNet, short convolution); DeepSeek's
/// lightning indexer and compressed pooling, whose scores only select keys and pool rows; and
/// the hyper-connection mixes, small weighted sums of the residual streams.
pub fn classify(graph: &Graph, op: &Op) -> Option<(OpRole, &'static str, [Option<DType>; 2])> {
    let dt = |t| graph.desc(t).dtype;
    let pair = |k: DType, v: DType| [Some(k), (v != k).then_some(v)];
    Some(match op {
        Op::Linear { .. } => (OpRole::Linear, "Linear", [None, None]),
        Op::MoeFfn { .. } => (OpRole::Linear, "MoeFfn", [None, None]),
        // The router GEMV of a routed-expert layer lowered on its own: the same projection an
        // `Op::MoeFfn` runs inside its `Part::Router`.
        Op::MoeRoute { .. } => (OpRole::Router, "MoeRoute", [None, None]),
        Op::Attention {
            k_cache, v_cache, ..
        } => (
            OpRole::Attention,
            "Attention",
            pair(dt(*k_cache), dt(*v_cache)),
        ),
        Op::Mla { k_cache, .. } => (OpRole::Attention, "Mla", [Some(dt(*k_cache)), None]),
        Op::WriteKv { cache, .. } => (OpRole::KvWrite, "WriteKv", [Some(dt(*cache)), None]),
        _ => return None,
    })
}

/// One distinct kind of dispatch a backend recorded: the phase and op it ran in, what it
/// computed in and the kernel that ran.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct DispatchTag {
    pub phase: Phase,
    pub role: OpRole,
    /// The op's kind, as the graph names it.
    pub op: &'static str,
    /// The op's graph ([`graph_id`]).
    pub graph: u64,
    /// The op's index in its graph's op list.
    pub index: u32,
    pub part: Part,
    /// `None`: the dispatch carried no precision: one marked as doing no matrix or attention
    /// arithmetic of its own (a quantize, a split-K reduce, a KV store or dequantize), or one
    /// left unmarked, which is also an [`Untagged`].
    pub prec: Option<Precision>,
    /// The order the dispatch's kernel sums in, for one the backend declares it for: beside a
    /// [`prec`](Self::prec) only. `None`: not declared, which says nothing about the order.
    pub order: Option<ReduceOrder>,
    /// What the dispatch rounded into its output, for one that did no arithmetic of its own.
    pub rounds: Option<Rounds>,
    /// The KV cache format the op read or wrote (one tag per format where K and V differ);
    /// `None` for a Linear.
    pub kv: Option<DType>,
    pub kernel: &'static str,
    /// `true` when the backend's precision table marks `kernel`'s row as a router row whose
    /// allowed descriptors are strictly f32 activations with f32 weights (plan 23 S5i). A
    /// dispatch is exempt from [`PhaseMath::mixed`] only when this is `true`, `role` is
    /// [`OpRole::Router`], and `prec` is f32 activations with f32 weights
    /// ([`Precision::is_f32_linear`]).
    pub router_row: bool,
}

impl DispatchTag {
    /// The data type the dispatch computed in.
    pub fn math(&self) -> Option<Math> {
        self.prec.map(Precision::math)
    }

    /// Whether this dispatch is exempt from [`PhaseMath::mixed`] as a declared f32 router: all
    /// three conditions hold — its precision-table row marks it the router (allowing only f32
    /// activations with f32 weights), its declared precision is f32 activations with f32 weights,
    /// and its [`OpRole`] is [`OpRole::Router`].
    pub fn is_router_exempt(&self) -> bool {
        self.router_row
            && self.role == OpRole::Router
            && self.prec.is_some_and(Precision::is_f32_linear)
    }

    /// Whether this dispatch is exempt from [`PhaseMath::mixed`] as a Linear over a weight stored
    /// F32: its [`OpRole`] is a projection's ([`OpRole::Linear`] or [`OpRole::Router`]), its
    /// declared precision is f32 activations with the weight read as stored in F32
    /// ([`Precision::is_f32_linear`]), and it is not already a router exempt by
    /// [`Self::is_router_exempt`]. The weight's data type comes from the file, not from a choice
    /// of route, so it does not mix the phase. A weight stored in another format that a kernel
    /// decodes to f32 ([`Weight::Widened`]), or an f32 weight computed in a narrower type, is not
    /// exempt.
    pub fn is_f32_weight_exempt(&self) -> bool {
        matches!(self.role, OpRole::Linear | OpRole::Router)
            && self.prec.is_some_and(Precision::is_f32_linear)
            && !self.is_router_exempt()
    }

    /// Whether this dispatch violates the router precision contract: a router op declaring
    /// non-f32 arithmetic (e.g. int8 or f16 operands), or a dispatch claiming a router-marked
    /// table row while declaring something other than f32 activations with f32 weights.
    pub fn is_router_conflict(&self) -> bool {
        let Some(prec) = self.prec else {
            return false;
        };
        (self.role == OpRole::Router && prec.math() != Math::F32)
            || (self.router_row && !prec.is_f32_linear())
    }
}

/// A dispatch of a Linear or attention op that its backend neither tagged with a data type nor
/// marked as doing no arithmetic, or such an op none of whose dispatches carried a data type: a
/// kernel the report cannot place.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct Untagged {
    pub phase: Phase,
    pub role: OpRole,
    /// The op's kind, as the graph names it.
    pub op: &'static str,
    /// The unmarked dispatch's kernel; `None` for the op as a whole.
    pub kernel: Option<&'static str>,
}

/// A dispatch whose declared precision disagrees with what wrote the buffers it read, or with
/// the weight it ran over: a mis-tag, or a kernel that does not read what its declaration says.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct Inconsistent {
    pub phase: Phase,
    /// The op's kind, as the graph names it.
    pub op: &'static str,
    /// The op's graph ([`graph_id`]).
    pub graph: u64,
    /// The op's index in its graph.
    pub index: u32,
    pub kernel: &'static str,
    pub declared: Precision,
    /// The rounding an input carried that `declared` does not accept; `None` when `declared`
    /// needs a rounding none of the inputs carried ([`Precision::needs`]), or when the weight
    /// disagrees instead (`weight`).
    pub read: Option<Rounds>,
    /// The data type the graph declares the op's weight in, when `declared` reads it as stored
    /// in F32 ([`Weight::F32`]) and it is not F32; `None` when the weight agrees.
    pub weight: Option<DType>,
}

/// What one op of a phase ran: the precision of each of its kernels of matrix or attention
/// arithmetic, and the roundings its other dispatches wrote.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct OpEntry {
    pub role: OpRole,
    /// The op's kind, as the graph names it.
    pub name: &'static str,
    pub math: Vec<(Part, Precision, &'static str)>,
    /// The order each kernel of [`Self::math`] was declared to sum in, for those that declared
    /// one. Kernels of one part may differ here: that is not a conflict.
    pub orders: Vec<(Part, ReduceOrder, &'static str)>,
    pub rounds: Vec<(Rounds, &'static str)>,
    pub kv: Vec<DType>,
}

impl OpEntry {
    /// An entry for the op `t` was filed under, holding nothing yet.
    fn new(t: &DispatchTag) -> OpEntry {
        OpEntry {
            role: t.role,
            name: t.op,
            math: Vec::new(),
            orders: Vec::new(),
            rounds: Vec::new(),
            kv: Vec::new(),
        }
    }

    /// Add what the dispatch `t` declared.
    fn file(&mut self, t: &DispatchTag) {
        // An op that carries both Router and Linear parts (`Op::MoeFfn`) keeps `OpRole::Linear`
        // regardless of which part's tag arrived first.
        if self.role == OpRole::Router && t.role == OpRole::Linear {
            self.role = OpRole::Linear;
        }
        if let Some(p) = t.prec {
            push_unique(&mut self.math, (t.part, p, t.kernel));
        }
        if let Some(o) = t.order {
            push_unique(&mut self.orders, (t.part, o, t.kernel));
        }
        if let Some(r) = t.rounds {
            push_unique(&mut self.rounds, (r, t.kernel));
        }
        if let Some(kv) = t.kv {
            push_unique(&mut self.kv, kv);
        }
    }

    /// Add everything `other`, an entry of the same op, holds.
    fn absorb(&mut self, other: &OpEntry) {
        if self.role == OpRole::Router && other.role == OpRole::Linear {
            self.role = OpRole::Linear;
        }
        for &m in &other.math {
            push_unique(&mut self.math, m);
        }
        for &o in &other.orders {
            push_unique(&mut self.orders, o);
        }
        for &r in &other.rounds {
            push_unique(&mut self.rounds, r);
        }
        for &kv in &other.kv {
            push_unique(&mut self.kv, kv);
        }
    }

    /// Put the entry's lists in a fixed order: they fill from sets, in whatever order those
    /// iterate.
    fn sort(&mut self) {
        self.math.sort_unstable();
        self.orders.sort_unstable();
        self.rounds
            .sort_by_key(|&(r, kernel)| (format!("{r:?}"), kernel));
        self.kv.sort_by_key(|d| format!("{d:?}"));
    }

    /// The parts of the op whose kernels declared more than one precision.
    fn conflicts(&self) -> Vec<Part> {
        let mut out = Vec::new();
        for &(part, p, _) in &self.math {
            if !out.contains(&part)
                && self
                    .math
                    .iter()
                    .any(|&(q, other, _)| q == part && other != p)
            {
                out.push(part);
            }
        }
        out
    }
}

/// The forwards a run executed of one graph in one phase: how many, and which of them replayed a
/// recording made in an earlier forward, filing no tag of their own.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct GraphForwards {
    /// Forwards executed, recorded or replayed; they are numbered from 0.
    pub run: u32,
    /// The numbers of the forwards that replayed a recording, ascending. Each ran what the last
    /// forward before it that filed tags ran.
    pub replayed: Vec<u32>,
}

/// What one phase of a run computed in.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct PhaseMath {
    /// The data types the phase's non-exempt Linear dispatches computed in, finest first.
    pub linear: Vec<Math>,
    /// The kernels of the phase's Linear dispatches over weights stored F32
    /// ([`DispatchTag::is_f32_weight_exempt`]), sorted. They compute in [`Math::F32`], count
    /// toward [`PhaseMath::effective`] and are left out of [`PhaseMath::linear`],
    /// [`PhaseMath::kernels`] and [`PhaseMath::mixed`].
    pub f32_weight: Vec<&'static str>,
    /// The data types the phase's router-exempt dispatches computed in (strictly `Math::F32`,
    /// where all three plan 23 S5i conditions held), finest first.
    pub router: Vec<Math>,
    /// The data types its attention dispatches computed in, finest first.
    pub attention: Vec<Math>,
    /// The KV cache formats its attention read and its KV stores wrote.
    pub kv: Vec<DType>,
    /// Every kernel that computed in a data type, except those of [`PhaseMath::f32_weight`], with
    /// its reporting bucket (`OpRole::Router` only for router-exempt dispatches; non-exempt
    /// routers file under `OpRole::Linear` beside dense Linears and experts so
    /// [`PhaseMath::linear_kernels`] lists every kernel behind [`PhaseMath::linear`] and
    /// [`PhaseMath::mixed`]) and that type, sorted.
    pub kernels: Vec<(OpRole, Math, &'static str)>,
    /// What the backend could not place, as `(role, op kind, kernel)` (see [`Untagged`]).
    pub untagged: Vec<(OpRole, &'static str, Option<&'static str>)>,
    /// Each tagged op by its graph ([`graph_id`]) and its index in it: the precision of every
    /// kernel it ran (and its order, where declared), over every forward of the run. In a report
    /// [`merged`](PrecisionReport::merge) over several runs, the union of the runs' ops.
    pub ops: BTreeMap<(u64, u32), OpEntry>,
    /// The ops whose forwards filed different entries (a precision, a rounding, a KV format), by
    /// graph, index and forward ([`PrecisionReport::from_forward_tags`]): what each forward that
    /// filed the op ran. The chunks of a prefill share a graph id, and a short last chunk can run
    /// other kernels than the chunks before it; an emulation reproduces such an op forward by
    /// forward. An op every forward of which filed alike, or a conflicted op, is in
    /// [`Self::ops`] only.
    pub forwards: BTreeMap<(u64, u32, u32), OpEntry>,
    /// The forwards the run executed of each graph ([`graph_id`]) in the phase; empty for a
    /// report built without them ([`PrecisionReport::from_tags`]).
    pub graph_forwards: BTreeMap<u64, GraphForwards>,
    /// The ops, by graph, index and part, whose kernels declared more than one precision in one
    /// forward or violated the router precision contract: ones an emulation of the run cannot
    /// reproduce op by op, and must refuse.
    pub conflicts: Vec<(u64, u32, Part)>,
    /// The dispatches whose declared precision disagreed with what wrote their inputs.
    pub inconsistent: Vec<Inconsistent>,
    /// The dispatches recorded under the ops the report classifies, counted by site. Beside the
    /// ops' filed entries, which say what each computed in, not how often.
    pub dispatched: DispatchCounts,
    /// The dispatches recorded under the ops [`classify`] does not name (norms, activations,
    /// RoPE, the residual adds): they carry no precision, order or verdict, and nothing but the
    /// count is filed.
    pub unclassified: DispatchCounts,
}

impl PhaseMath {
    /// The coarsest class among the phase's Linear (those over F32-stored weights included),
    /// router and attention dispatches; `None` when the phase ran none. A phase whose only
    /// Linears are over F32-stored weights is [`MathClass::F32`] unless its attention is coarser.
    pub fn effective(&self) -> Option<MathClass> {
        let f32_weight = (!self.f32_weight.is_empty()).then_some(Math::F32);
        self.linear
            .iter()
            .chain(&self.router)
            .chain(&self.attention)
            .chain(&f32_weight)
            .map(|m| m.class())
            .max()
    }

    /// The phase's non-exempt Linears computed in more than one class: int8 beside float, f16
    /// operands beside f32. Int8 dispatches with different activation quantizers are one class.
    /// An f32 router is exempt only when all three plan 23 S5i conditions hold
    /// ([`DispatchTag::is_router_exempt`]), and a Linear over a weight stored F32 computed in f32
    /// is exempt ([`DispatchTag::is_f32_weight_exempt`]).
    pub fn mixed(&self) -> bool {
        let mut classes = self.linear.iter().map(|m| m.class());
        classes
            .next()
            .is_some_and(|first| classes.any(|c| c != first))
    }

    /// The phase ran no tagged op.
    pub fn is_empty(&self) -> bool {
        self.linear.is_empty()
            && self.f32_weight.is_empty()
            && self.router.is_empty()
            && self.attention.is_empty()
            && self.kv.is_empty()
            && self.untagged.is_empty()
            && self.inconsistent.is_empty()
            && self.conflicts.is_empty()
    }

    /// The Linear kernels of each class, for a mixed phase: which kernels computed in which
    /// data type.
    pub fn linear_kernels(&self) -> Vec<(Math, &'static str)> {
        self.kernels
            .iter()
            .filter(|(r, ..)| *r == OpRole::Linear)
            .map(|&(_, m, k)| (m, k))
            .collect()
    }

    fn add(&mut self, t: &DispatchTag) {
        if t.is_router_conflict() {
            push_unique(&mut self.conflicts, (t.graph, t.index, t.part));
        }
        if let Some(m) = t.math() {
            if t.is_router_exempt() {
                push_unique(&mut self.router, m);
                push_unique(&mut self.kernels, (OpRole::Router, m, t.kernel));
            } else if t.is_f32_weight_exempt() {
                push_unique(&mut self.f32_weight, t.kernel);
            } else {
                let (set, kernel_role) = match t.role {
                    OpRole::Linear | OpRole::Router => (&mut self.linear, OpRole::Linear),
                    OpRole::Attention | OpRole::KvWrite => (&mut self.attention, t.role),
                };
                push_unique(set, m);
                push_unique(&mut self.kernels, (kernel_role, m, t.kernel));
            }
        }
        if let Some(kv) = t.kv {
            push_unique(&mut self.kv, kv);
        }
        self.ops
            .entry((t.graph, t.index))
            .or_insert_with(|| OpEntry::new(t))
            .file(t);
    }

    fn sort(&mut self) {
        self.linear.sort_unstable();
        self.f32_weight.sort_unstable();
        self.router.sort_unstable();
        self.attention.sort_unstable();
        self.kv.sort_by_key(|d| format!("{d:?}"));
        self.kernels.sort_unstable();
        self.untagged.sort_unstable();
        self.conflicts.sort_unstable();
        self.inconsistent.sort_by_key(|i| {
            (
                i.graph,
                i.index,
                i.kernel,
                format!("{:?}", (i.declared, i.read, i.weight)),
            )
        });
        for e in self.ops.values_mut().chain(self.forwards.values_mut()) {
            e.sort();
        }
    }

    fn merge(&mut self, other: &PhaseMath) {
        for &m in &other.linear {
            push_unique(&mut self.linear, m);
        }
        for &k in &other.f32_weight {
            push_unique(&mut self.f32_weight, k);
        }
        for &m in &other.router {
            push_unique(&mut self.router, m);
        }
        for &m in &other.attention {
            push_unique(&mut self.attention, m);
        }
        for &kv in &other.kv {
            push_unique(&mut self.kv, kv);
        }
        for &k in &other.kernels {
            push_unique(&mut self.kernels, k);
        }
        for &u in &other.untagged {
            push_unique(&mut self.untagged, u);
        }
        for (&i, e) in &other.ops {
            match self.ops.get_mut(&i) {
                None => {
                    self.ops.insert(i, e.clone());
                }
                Some(mine) => mine.absorb(e),
            }
        }
        for (&i, e) in &other.forwards {
            match self.forwards.get_mut(&i) {
                None => {
                    self.forwards.insert(i, e.clone());
                }
                Some(mine) => mine.absorb(e),
            }
        }
        for (&g, f) in &other.graph_forwards {
            let mine = self.graph_forwards.entry(g).or_default();
            mine.run += f.run;
            for &n in &f.replayed {
                push_unique(&mut mine.replayed, n);
            }
            mine.replayed.sort_unstable();
        }
        for &c in &other.conflicts {
            push_unique(&mut self.conflicts, c);
        }
        for &c in &other.inconsistent {
            push_unique(&mut self.inconsistent, c);
        }
        dispatches::merge_counts(&mut self.dispatched, &other.dispatched);
        dispatches::merge_counts(&mut self.unclassified, &other.unclassified);
        self.sort();
    }
}

fn push_unique<T: PartialEq>(v: &mut Vec<T>, x: T) {
    if !v.contains(&x) {
        v.push(x);
    }
}

fn list<T: std::fmt::Display>(v: &[T]) -> String {
    if v.is_empty() {
        "none".to_string()
    } else {
        v.iter().map(T::to_string).collect::<Vec<_>>().join(" ")
    }
}

impl std::fmt::Display for PhaseMath {
    /// One line: the effective class, `MIXED` when the Linears mixed classes, then the Linear
    /// data types, the kernels over F32-stored weights (when any), the exempt-router data types
    /// (when any), the attention data types and the KV formats, every untagged op, how many ops
    /// differ by forward ([`Self::forwards`]), every conflicted op (multiple precisions in one
    /// part in one forward or a router precision contract violation), and every dispatch
    /// inconsistent with its inputs.
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        if self.is_empty() {
            return f.write_str("no tagged op");
        }
        match self.effective() {
            Some(c) => write!(f, "{c}")?,
            None => f.write_str("no arithmetic")?,
        }
        if self.mixed() {
            f.write_str(" MIXED")?;
        }
        let kv = self.kv.iter().map(|d| format!("{d:?}")).collect::<Vec<_>>();
        write!(f, "; linear {}", list(&self.linear))?;
        if !self.f32_weight.is_empty() {
            write!(f, "; f32-weight {}", self.f32_weight.join(" "))?;
        }
        if !self.router.is_empty() {
            write!(f, "; router {}", list(&self.router))?;
        }
        write!(
            f,
            "; attention {}; KV {}",
            list(&self.attention),
            if kv.is_empty() {
                "none".to_string()
            } else {
                kv.join(" ")
            }
        )?;
        if !self.untagged.is_empty() {
            let u = self
                .untagged
                .iter()
                .map(|(r, op, k)| match k {
                    Some(k) => format!("{op} ({r:?}) {k}"),
                    None => format!("{op} ({r:?})"),
                })
                .collect::<Vec<_>>();
            write!(f, "; UNTAGGED {}", u.join(" "))?;
        }
        let by_forward = {
            let mut ops: Vec<(u64, u32)> = self.forwards.keys().map(|&(g, i, _)| (g, i)).collect();
            ops.dedup();
            ops.len()
        };
        if by_forward > 0 {
            write!(f, "; {by_forward} ops by forward")?;
        }
        if !self.conflicts.is_empty() {
            let c = self
                .conflicts
                .iter()
                .map(|(g, i, p)| format!("op {i}@{g:016x} {p:?}"))
                .collect::<Vec<_>>();
            write!(f, "; CONFLICT {}", c.join(" "))?;
        }
        if !self.inconsistent.is_empty() {
            let c = self
                .inconsistent
                .iter()
                .map(|i| {
                    let read = match (i.weight, i.read) {
                        (Some(w), _) => format!("an F32 weight stored {w:?}"),
                        (None, Some(r)) => format!("{r:?}"),
                        (None, None) => "no producer".to_string(),
                    };
                    format!(
                        "{} op {}@{:016x} {}: declared {:?}, read {read}",
                        i.op, i.index, i.graph, i.kernel, i.declared
                    )
                })
                .collect::<Vec<_>>();
            write!(f, "; INCONSISTENT {}", c.join("; "))?;
        }
        Ok(())
    }
}

/// What a run computed in, per phase.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct PrecisionReport {
    pub prefill: PhaseMath,
    pub decode: PhaseMath,
    /// The dispatches made outside every op of a phase, counted by site. With each phase's
    /// [`PhaseMath::dispatched`] and [`PhaseMath::unclassified`] they are every dispatch
    /// recorded.
    pub unplaced: BTreeMap<UnplacedSite, u64>,
}

impl PrecisionReport {
    /// [`Self::from_forward_tags`] for tags that all belong to one forward of their graph, with
    /// no count of the forwards run.
    pub fn from_tags<'a>(
        tags: impl IntoIterator<Item = &'a DispatchTag>,
        untagged: impl IntoIterator<Item = &'a Untagged>,
        inconsistent: impl IntoIterator<Item = &'a Inconsistent>,
    ) -> Self {
        Self::from_forward_tags(tags.into_iter().map(|t| (0, t)), [], untagged, inconsistent)
    }

    /// Fold a backend's recorded tags, each with the forward it was filed in (the count of
    /// earlier forwards of its graph in its phase), the forwards it ran of each graph in each
    /// phase, the ops it could not tag, and the dispatches inconsistent with their inputs into
    /// the per-phase report. An op whose kernels declared two precisions for one part in one
    /// forward is a conflict; an op whose forwards filed anything differently (a precision, a
    /// rounding, a KV format) is kept forward by forward ([`PhaseMath::forwards`]).
    pub fn from_forward_tags<'a>(
        tags: impl IntoIterator<Item = (u32, &'a DispatchTag)>,
        forwards: impl IntoIterator<Item = (Phase, u64, GraphForwards)>,
        untagged: impl IntoIterator<Item = &'a Untagged>,
        inconsistent: impl IntoIterator<Item = &'a Inconsistent>,
    ) -> Self {
        let mut r = PrecisionReport::default();
        let (mut prefill, mut decode) = (BTreeMap::new(), BTreeMap::new());
        for (forward, t) in tags {
            r.phase_mut(t.phase).add(t);
            let by_forward: &mut BTreeMap<(u64, u32, u32), OpEntry> = match t.phase {
                Phase::Prefill => &mut prefill,
                Phase::Decode => &mut decode,
            };
            by_forward
                .entry((t.graph, t.index, forward))
                .or_insert_with(|| OpEntry::new(t))
                .file(t);
        }
        for (phase, graph, f) in forwards {
            r.phase_mut(phase).graph_forwards.insert(graph, f);
        }
        for u in untagged {
            push_unique(&mut r.phase_mut(u.phase).untagged, (u.role, u.op, u.kernel));
        }
        for &i in inconsistent {
            push_unique(&mut r.phase_mut(i.phase).inconsistent, i);
        }
        for (p, mut by_forward) in [(&mut r.prefill, prefill), (&mut r.decode, decode)] {
            for e in by_forward.values_mut() {
                e.sort();
            }
            for (&(g, i, _), e) in &by_forward {
                for part in e.conflicts() {
                    push_unique(&mut p.conflicts, (g, i, part));
                }
            }
            // The ops some forward filed differently from the op's first forward; a conflicted op
            // is refused whole, so it is not split.
            let mut differs = std::collections::BTreeSet::new();
            let mut first: BTreeMap<(u64, u32), &OpEntry> = BTreeMap::new();
            for (&(g, i, _), e) in &by_forward {
                if *first.entry((g, i)).or_insert(e) != e {
                    differs.insert((g, i));
                }
            }
            for &(g, i, _) in &p.conflicts {
                differs.remove(&(g, i));
            }
            p.forwards = by_forward
                .into_iter()
                .filter(|((g, i, _), _)| differs.contains(&(*g, *i)))
                .collect();
            p.sort();
        }
        r
    }

    pub fn phase(&self, p: Phase) -> &PhaseMath {
        match p {
            Phase::Prefill => &self.prefill,
            Phase::Decode => &self.decode,
        }
    }

    fn phase_mut(&mut self, p: Phase) -> &mut PhaseMath {
        match p {
            Phase::Prefill => &mut self.prefill,
            Phase::Decode => &mut self.decode,
        }
    }

    /// Fold `other` in: the union of each phase's sets, as for one configuration's runs over
    /// several prompts. Conflicts stay those found within a forward of a run: two runs of one op
    /// on different kernels (a short and a long prompt) are not one. The forwards of an op are
    /// merged by number and the forward counts summed, so a merged report's
    /// [`PhaseMath::forwards`] and [`PhaseMath::graph_forwards`] describe no one run.
    pub fn merge(&mut self, other: &PrecisionReport) {
        self.prefill.merge(&other.prefill);
        self.decode.merge(&other.decode);
        for (&site, &n) in &other.unplaced {
            self.add_unplaced(site, n);
        }
    }

    /// Any phase's Linears mixed classes.
    pub fn mixed(&self) -> bool {
        self.prefill.mixed() || self.decode.mixed()
    }

    /// Everything either phase could not place, as `(phase, role, op kind, kernel)`.
    pub fn untagged(
        &self,
    ) -> impl Iterator<Item = (Phase, OpRole, &'static str, Option<&'static str>)> + '_ {
        [Phase::Prefill, Phase::Decode].into_iter().flat_map(|p| {
            self.phase(p)
                .untagged
                .iter()
                .map(move |&(r, op, k)| (p, r, op, k))
        })
    }

    /// Every dispatch of either phase whose declared precision disagreed with its inputs.
    pub fn inconsistent(&self) -> impl Iterator<Item = &Inconsistent> + '_ {
        self.prefill
            .inconsistent
            .iter()
            .chain(&self.decode.inconsistent)
    }

    /// Every op of either phase whose kernels declared conflicting precisions in one forward or
    /// violated the router precision contract, as `(phase, graph, index, part)`.
    pub fn conflicts(&self) -> impl Iterator<Item = (Phase, u64, u32, Part)> + '_ {
        [Phase::Prefill, Phase::Decode].into_iter().flat_map(|p| {
            self.phase(p)
                .conflicts
                .iter()
                .map(move |&(g, i, part)| (p, g, i, part))
        })
    }
}

impl std::fmt::Display for PrecisionReport {
    /// Two lines, `prefill: …` and `decode: …` ([`PhaseMath`]'s line), each followed for a mixed
    /// phase by the Linear kernels of each data type.
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        for (i, (name, p)) in [("prefill", &self.prefill), ("decode", &self.decode)]
            .into_iter()
            .enumerate()
        {
            if i > 0 {
                writeln!(f)?;
            }
            write!(f, "{name}: {p}")?;
            if p.mixed() {
                let k = p
                    .linear_kernels()
                    .iter()
                    .map(|(m, k)| format!("{k}={m}"))
                    .collect::<Vec<_>>();
                write!(f, "\n  {name} linear kernels: {}", k.join(" "))?;
            }
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A precision the report files under `m`, for an op of `role`.
    fn prec(m: Math, role: OpRole) -> Precision {
        if !matches!(role, OpRole::Linear | OpRole::Router) {
            let r = if m == Math::F32 {
                Round::None
            } else {
                Round::F16
            };
            return Precision::Attention {
                q: Round::F16,
                k: KvRead::Stored,
                v: KvRead::Stored,
                s: r,
                p: r,
                acc: Acc::F32,
                q_scaled: false,
                kv_tile: None,
            };
        }
        let quant = |block, variant| Act::Int8 {
            quant: Int8Quant {
                block,
                variant,
                scale: ScaleType::F16,
                rounding: QRound::TiesEven,
            },
            fused: false,
        };
        let act = match m {
            Math::F32 => Act::F32,
            Math::F16Operand => Act::F16,
            Math::Bf16Operand => Act::Bf16,
            Math::Fp8 => Act::Fp8,
            Math::Int8(Int8Act::Block32) => quant(Int8Block::B32, Int8Variant::Plain),
            Math::Int8(Int8Act::Block32Outlier) => quant(Int8Block::B32, Int8Variant::Outlier),
            Math::Int8(Int8Act::Block32TwoCode) => quant(Int8Block::B32, Int8Variant::TwoCode),
            Math::Int8(Int8Act::Row) => quant(Int8Block::Row, Int8Variant::Plain),
        };
        Precision::Linear {
            act,
            weight: Weight::Widened,
            acc: Acc::F32,
        }
    }

    /// A tag of an op of its own (each call takes the next op index).
    fn tag(phase: Phase, role: OpRole, math: Option<Math>, kernel: &'static str) -> DispatchTag {
        use std::sync::atomic::{AtomicU32, Ordering};
        static NEXT: AtomicU32 = AtomicU32::new(0);
        DispatchTag {
            phase,
            role,
            op: "Op",
            graph: 0,
            index: NEXT.fetch_add(1, Ordering::Relaxed),
            part: Part::Whole,
            prec: math.map(|m| prec(m, role)),
            rounds: None,
            kv: None,
            kernel,
            router_row: false,
            order: None,
        }
    }

    const B32: Math = Math::Int8(Int8Act::Block32);

    #[test]
    fn the_coarsest_class_wins() {
        let tags = [
            tag(Phase::Prefill, OpRole::Linear, Some(Math::F32), "a"),
            tag(
                Phase::Prefill,
                OpRole::Attention,
                Some(Math::F16Operand),
                "b",
            ),
            tag(Phase::Decode, OpRole::Linear, Some(Math::F32), "c"),
            tag(Phase::Decode, OpRole::Attention, Some(Math::F32), "d"),
        ];
        let r = PrecisionReport::from_tags(&tags, &[], &[]);
        assert_eq!(r.prefill.effective(), Some(MathClass::F16Operand));
        assert_eq!(r.decode.effective(), Some(MathClass::F32));
        let mut int8 = tags.to_vec();
        int8.push(tag(Phase::Decode, OpRole::Linear, Some(B32), "e"));
        let r = PrecisionReport::from_tags(&int8, &[], &[]);
        assert_eq!(r.decode.effective(), Some(MathClass::Int8));
        assert_eq!(r.prefill.effective(), Some(MathClass::F16Operand));
        let fp8 = [tag(Phase::Prefill, OpRole::Linear, Some(Math::Fp8), "f")];
        let mut all = int8.clone();
        all.extend(fp8);
        let r = PrecisionReport::from_tags(&all, &[], &[]);
        assert_eq!(r.prefill.effective(), Some(MathClass::Fp8));
        assert!(MathClass::F32 < MathClass::F16Operand && MathClass::F16Operand < MathClass::Int8);
    }

    #[test]
    fn mixed_is_more_than_one_linear_class() {
        // Attention in another class than the Linears is not mixing: only the Linears count.
        let one = [
            tag(Phase::Prefill, OpRole::Linear, Some(B32), "mmq"),
            tag(
                Phase::Prefill,
                OpRole::Linear,
                Some(Math::Int8(Int8Act::Row)),
                "i8cm_row",
            ),
            tag(
                Phase::Prefill,
                OpRole::Attention,
                Some(Math::F16Operand),
                "fa",
            ),
            tag(Phase::Prefill, OpRole::Linear, None, "quant_q8"),
        ];
        let r = PrecisionReport::from_tags(&one, &[], &[]);
        assert!(!r.prefill.mixed(), "two int8 quantizers are one class");
        assert!(!r.mixed());
        let mut two = one.to_vec();
        two.push(tag(
            Phase::Prefill,
            OpRole::Linear,
            Some(Math::F32),
            "kq_fma",
        ));
        let r = PrecisionReport::from_tags(&two, &[], &[]);
        assert!(r.prefill.mixed() && r.mixed() && !r.decode.mixed());
        assert_eq!(
            r.prefill.linear_kernels(),
            vec![
                (Math::F32, "kq_fma"),
                (B32, "mmq"),
                (Math::Int8(Int8Act::Row), "i8cm_row")
            ]
        );
        let text = r.to_string();
        assert!(text.contains("prefill: Int8 MIXED;"), "{text}");
        assert!(text.contains("kq_fma=F32"), "{text}");
        // f16 operands beside f32 is mixing too.
        let float = [
            tag(Phase::Decode, OpRole::Linear, Some(Math::F32), "gemv"),
            tag(Phase::Decode, OpRole::Linear, Some(Math::F16Operand), "cm"),
        ];
        assert!(PrecisionReport::from_tags(&float, &[], &[]).decode.mixed());
    }

    #[test]
    fn kv_formats_untagged_ops_and_merging() {
        let mut w = tag(Phase::Decode, OpRole::KvWrite, None, "store_q8");
        w.kv = Some(DType::Q8_0);
        let mut a = tag(Phase::Decode, OpRole::Attention, Some(Math::F32), "split");
        a.kv = Some(DType::F16);
        let u = Untagged {
            phase: Phase::Decode,
            role: OpRole::Linear,
            op: "Linear",
            kernel: Some("gemv"),
        };
        let r = PrecisionReport::from_tags(&[w, a], &[u], &[]);
        assert_eq!(r.decode.kv, vec![DType::F16, DType::Q8_0]);
        assert_eq!(
            r.decode.untagged,
            vec![(OpRole::Linear, "Linear", Some("gemv"))]
        );
        assert_eq!(
            r.untagged().collect::<Vec<_>>(),
            vec![(Phase::Decode, OpRole::Linear, "Linear", Some("gemv"))]
        );
        assert!(r.prefill.is_empty());
        assert!(r.to_string().contains("UNTAGGED Linear (Linear) gemv"));
        let mut m = PrecisionReport::from_tags(
            &[tag(Phase::Decode, OpRole::Linear, Some(B32), "mmv")],
            &[],
            &[],
        );
        assert!(!m.decode.mixed());
        m.merge(&PrecisionReport::from_tags(
            &[tag(Phase::Decode, OpRole::Linear, Some(Math::F32), "fma")],
            &[],
            &[],
        ));
        assert!(m.decode.mixed(), "a union over prompts sees both classes");
    }

    const PLAIN: Int8Quant = Int8Quant {
        block: Int8Block::B32,
        variant: Int8Variant::Plain,
        scale: ScaleType::F16,
        rounding: QRound::TiesEven,
    };

    fn int8(quant: Int8Quant) -> Precision {
        Precision::Linear {
            act: Act::Int8 {
                quant,
                fused: false,
            },
            weight: Weight::Int8Codes { min: MinSum::None },
            acc: Acc::I32,
        }
    }

    /// Each precision files under the data type the S1 report used for its kernels.
    #[test]
    fn a_precision_files_under_its_data_type() {
        let outlier = Int8Quant {
            variant: Int8Variant::Outlier,
            ..PLAIN
        };
        let row = Int8Quant {
            block: Int8Block::Row,
            ..PLAIN
        };
        assert_eq!(int8(PLAIN).math(), B32);
        assert_eq!(int8(outlier).math(), Math::Int8(Int8Act::Block32Outlier));
        assert_eq!(int8(row).math(), Math::Int8(Int8Act::Row));
        let coopmat = Precision::Linear {
            act: Act::F16,
            weight: Weight::f16_from(DType::Q4K),
            acc: Acc::F32,
        };
        assert_eq!(coopmat.math(), Math::F16Operand);
        assert_eq!(Weight::f16_from(DType::F16), Weight::F16 { exact: true });
        assert_eq!(Weight::bf16_from(DType::F16), Weight::Bf16 { exact: false });
        let attn = |s, p| Precision::Attention {
            q: Round::F16,
            k: KvRead::Stored,
            v: KvRead::Stored,
            s,
            p,
            acc: Acc::F32,
            q_scaled: false,
            kv_tile: None,
        };
        assert_eq!(attn(Round::None, Round::None).math(), Math::F32);
        assert_eq!(attn(Round::None, Round::F16).math(), Math::F16Operand);
        assert_eq!(attn(Round::F16, Round::F16).math(), Math::F16Operand);
    }

    /// A reader accepts the rounding its declaration names and refuses another quantizer's: the
    /// check a mis-tagged GEMM fails.
    #[test]
    fn a_reader_accepts_only_the_rounding_it_declares() {
        let outlier = Int8Quant {
            variant: Int8Variant::Outlier,
            ..PLAIN
        };
        assert!(int8(PLAIN).accepts(Rounds::ActInt8(PLAIN)));
        assert!(!int8(PLAIN).accepts(Rounds::ActInt8(outlier)));
        let f32 = prec(Math::F32, OpRole::Linear);
        assert!(!f32.accepts(Rounds::ActInt8(PLAIN)));
        assert!(!f32.accepts(Rounds::F16), "f16 activations read as f32");
        assert!(prec(Math::F16Operand, OpRole::Linear).accepts(Rounds::F16));
        let fused = Precision::Linear {
            act: Act::Int8 {
                quant: PLAIN,
                fused: true,
            },
            weight: Weight::Int8Codes { min: MinSum::None },
            acc: Acc::I32,
        };
        assert!(!fused.accepts(Rounds::ActInt8(PLAIN)));
        assert!(fused.needs().is_none());
        assert!(int8(PLAIN).needs().unwrap()(Rounds::ActInt8(outlier)));
        assert!(!int8(PLAIN).needs().unwrap()(Rounds::F16));
        let flash = prec(Math::F16Operand, OpRole::Attention);
        assert!(flash.accepts(Rounds::ProbsF16) && flash.accepts(Rounds::KvDequantF16));
        assert!(!prec(Math::F32, OpRole::Attention).accepts(Rounds::ProbsF16));
        let inline = Precision::Attention {
            q: Round::F16,
            k: KvRead::F16Inline,
            v: KvRead::Stored,
            s: Round::None,
            p: Round::None,
            acc: Acc::F32,
            q_scaled: false,
            kv_tile: None,
        };
        assert!(!inline.accepts(Rounds::KvDequantF16));
        assert!(inline.accepts(Rounds::Kv {
            src: Round::F16,
            dst: DType::Q4_0
        }));
    }

    /// The ops map keeps each op's precisions and roundings by index; two precisions in one part
    /// of one op are a conflict, in different parts they are not; a merge keeps each run's.
    #[test]
    fn ops_are_kept_by_index_and_conflicts_by_part() {
        use crate::emulate::order::{BlockSum, Int8Order, Lanes, Term};
        let t = |index, part, prec, rounds, kernel| DispatchTag {
            phase: Phase::Prefill,
            role: OpRole::Linear,
            op: "MoeFfn",
            graph: 0,
            index,
            part,
            prec,
            rounds,
            kv: None,
            kernel,
            router_row: false,
            order: None,
        };
        let f32 = prec(Math::F32, OpRole::Linear);
        let tags = [
            t(7, Part::Router, Some(f32), None, "gemv"),
            t(
                7,
                Part::ExpertsGateUp,
                None,
                Some(Rounds::ActInt8(PLAIN)),
                "quant_q8",
            ),
            t(7, Part::ExpertsGateUp, Some(int8(PLAIN)), None, "mmq"),
            t(7, Part::ExpertsDown, Some(int8(PLAIN)), None, "mmq"),
        ];
        let r = PrecisionReport::from_tags(&tags, &[], &[]);
        let e = &r.prefill.ops[&(0, 7)];
        assert_eq!(e.name, "MoeFfn");
        assert_eq!(e.math.len(), 3);
        assert_eq!(e.rounds, vec![(Rounds::ActInt8(PLAIN), "quant_q8")]);
        assert!(r.prefill.conflicts.is_empty(), "{}", r.prefill);
        let mut two = tags.to_vec();
        two.push(t(7, Part::ExpertsDown, Some(f32), None, "fma"));
        two.push(t(9, Part::Whole, Some(f32), None, "gemv"));
        let c = PrecisionReport::from_tags(&two, &[], &[]);
        assert_eq!(c.prefill.conflicts, vec![(0, 7, Part::ExpertsDown)]);
        assert_eq!(
            c.conflicts().collect::<Vec<_>>(),
            vec![(Phase::Prefill, 0, 7, Part::ExpertsDown)]
        );
        assert!(
            c.to_string()
                .contains("CONFLICT op 7@0000000000000000 ExpertsDown"),
            "{c}"
        );
        // Merged runs keep their own conflicts and add none of their own.
        let mut m = r.clone();
        m.merge(&PrecisionReport::from_tags(
            &[t(7, Part::ExpertsDown, Some(f32), None, "fma")],
            &[],
            &[],
        ));
        assert!(m.prefill.conflicts.is_empty());
        assert_eq!(m.prefill.ops[&(0, 7)].math.len(), 4);
        m.merge(&c);
        assert_eq!(m.prefill.conflicts, vec![(0, 7, Part::ExpertsDown)]);
        // And each run's orders, sorted, whichever run came first.
        let lanes = |n| ReduceOrder::Int8Lanes {
            order: Int8Order {
                lanes: Lanes::Strided(n),
                term: Term::ScaledThenMinusMin,
            },
            form: Term::ScaledThenMinusMin.form(),
            block_sum: BlockSum::Elements,
        };
        let run = |n, kernel| {
            let tag = DispatchTag {
                order: Some(lanes(n)),
                ..t(7, Part::ExpertsDown, Some(int8(PLAIN)), None, kernel)
            };
            PrecisionReport::from_tags(&[tag], &[], &[])
        };
        let mut merged = run(64, "b");
        merged.merge(&run(16, "a"));
        assert_eq!(
            merged.prefill.ops[&(0, 7)].orders,
            vec![
                (Part::ExpertsDown, lanes(16), "a"),
                (Part::ExpertsDown, lanes(64), "b")
            ]
        );
    }

    /// An op whose forwards each declared one precision, but not the same one, is kept forward by
    /// forward and is no conflict; one forward declaring two still is, and is not kept by
    /// forward; an op every forward of which declared alike is not kept by forward.
    #[test]
    fn an_op_that_differs_only_between_forwards_is_kept_by_forward_not_refused() {
        let t = |index, prec, kernel| DispatchTag {
            phase: Phase::Prefill,
            role: OpRole::Linear,
            op: "Linear",
            graph: 5,
            index,
            part: Part::Whole,
            prec: Some(prec),
            rounds: None,
            kv: None,
            kernel,
            router_row: false,
            order: None,
        };
        let f32 = prec(Math::F32, OpRole::Linear);
        let (a, b, same) = (
            t(3, int8(PLAIN), "mmq"),
            t(3, f32, "gemv"),
            t(4, f32, "gemv"),
        );
        let r = PrecisionReport::from_forward_tags(
            [(0, &a), (0, &same), (1, &b), (1, &same)],
            [],
            &[],
            &[],
        );
        assert!(r.prefill.conflicts.is_empty(), "{r}");
        assert_eq!(
            r.prefill.forwards.keys().copied().collect::<Vec<_>>(),
            vec![(5, 3, 0), (5, 3, 1)]
        );
        assert_eq!(
            r.prefill.forwards[&(5, 3, 0)].math,
            vec![(Part::Whole, int8(PLAIN), "mmq")]
        );
        assert_eq!(
            r.prefill.forwards[&(5, 3, 1)].math,
            vec![(Part::Whole, f32, "gemv")]
        );
        assert_eq!(r.prefill.ops[&(5, 3)].math.len(), 2, "the union keeps both");
        assert!(r.to_string().contains("1 ops by forward"), "{r}");
        // Both in one forward: a conflict, refused whole rather than kept by forward.
        let one = PrecisionReport::from_forward_tags([(0, &a), (1, &a), (1, &b)], [], &[], &[]);
        assert_eq!(one.prefill.conflicts, vec![(5, 3, Part::Whole)]);
        assert!(one.prefill.forwards.is_empty(), "{one}");
        assert!(!one.to_string().contains("by forward"), "{one}");
    }

    /// An op whose forwards declared one precision but rounded differently (a dequantizing
    /// prepass in one, none in the other) is kept forward by forward; so is one whose forwards
    /// read different KV formats.
    #[test]
    fn an_op_whose_forwards_round_differently_is_kept_by_forward() {
        let attn = Precision::Attention {
            q: Round::F16,
            k: KvRead::Stored,
            v: KvRead::Stored,
            s: Round::None,
            p: Round::None,
            acc: Acc::F32,
            q_scaled: false,
            kv_tile: None,
        };
        let t = |prec, rounds, kv, kernel| DispatchTag {
            phase: Phase::Prefill,
            role: OpRole::Attention,
            op: "Attention",
            graph: 5,
            index: 6,
            part: Part::Whole,
            prec,
            rounds,
            kv: Some(kv),
            kernel,
            router_row: false,
            order: None,
        };
        let flash = t(Some(attn), None, DType::Q8_0, "flash");
        let deq = t(None, Some(Rounds::KvDequantF16), DType::Q8_0, "dequant");
        let r =
            PrecisionReport::from_forward_tags([(0, &flash), (0, &deq), (1, &flash)], [], &[], &[]);
        assert!(r.prefill.conflicts.is_empty(), "{r}");
        assert_eq!(
            r.prefill.forwards.keys().copied().collect::<Vec<_>>(),
            vec![(5, 6, 0), (5, 6, 1)]
        );
        assert!(r.prefill.forwards[&(5, 6, 1)].rounds.is_empty());
        let f16_kv = t(Some(attn), None, DType::F16, "flash");
        let r = PrecisionReport::from_forward_tags([(0, &flash), (1, &f16_kv)], [], &[], &[]);
        assert_eq!(r.prefill.forwards.len(), 2, "{r}");
    }

    /// An inconsistent dispatch shows in its phase, in the report's line and its iterator.
    #[test]
    fn inconsistent_dispatches_are_reported() {
        let i = Inconsistent {
            phase: Phase::Decode,
            op: "Linear",
            graph: 0,
            index: 3,
            kernel: "mmq",
            declared: int8(PLAIN),
            read: None,
            weight: None,
        };
        let r = PrecisionReport::from_tags(&[], &[], &[i]);
        assert_eq!(r.decode.inconsistent, vec![i]);
        assert!(!r.decode.is_empty());
        assert_eq!(r.inconsistent().count(), 1);
        let text = r.to_string();
        assert!(
            text.contains("INCONSISTENT Linear op 3@0000000000000000 mmq")
                && text.contains("no producer"),
            "{text}"
        );
        let stored = Inconsistent {
            kernel: "native_gemv_f32_v4",
            declared: F32_WEIGHT,
            weight: Some(DType::Q8_0),
            ..i
        };
        let text = PrecisionReport::from_tags(&[], &[], &[stored]).to_string();
        assert!(text.contains("read an F32 weight stored Q8_0"), "{text}");
    }

    /// One index in two graphs is two ops, never a conflict; the id follows the op kinds, not the
    /// shapes, so two chunks of one prefill share it.
    #[test]
    fn ops_of_two_graphs_are_kept_apart() {
        use crate::graph::{Graph, Op};
        use crate::TensorDesc;
        let mut g = Graph::new();
        let x = g.internal(TensorDesc::new(vec![64], DType::F32));
        let y = g.internal(TensorDesc::new(vec![64], DType::F32));
        let w = g.internal(TensorDesc::new(vec![64], DType::Q4K));
        let lin = |m| Op::Linear {
            x,
            weight: w,
            dst: y,
            m,
            in_f: 64,
            out_f: 1,
            w_off: 0,
        };
        g.push(lin(1));
        let mut chunk = g.clone();
        chunk.ops[0] = lin(32);
        assert_eq!(graph_id(&g), graph_id(&chunk), "two shapes of one forward");
        let mut more = g.clone();
        more.push(lin(1));
        assert_ne!(graph_id(&g), graph_id(&more), "another op list");
        // An MTP verify forward builds the decode graph's ops at k+1 rows.
        let mut verify = g.clone();
        verify.ops[0] = lin(3);
        verify.mtp_verify = true;
        assert_ne!(graph_id(&g), graph_id(&verify), "a verify forward");
        let mut a = tag(Phase::Decode, OpRole::Linear, Some(Math::F32), "gemv");
        let mut c = tag(Phase::Decode, OpRole::Linear, Some(B32), "mmv");
        a.index = 0;
        c.index = 0;
        c.graph = graph_id(&verify);
        let r = PrecisionReport::from_tags(&[a, c], &[], &[]);
        assert_eq!(r.decode.ops.len(), 2);
        assert!(r.decode.conflicts.is_empty(), "{r}");
    }

    /// Trailing `Op::Copy` ops into a `TensorKind::Output` tensor do not change `graph_id` (so a
    /// staged discrete GPU appending an in-graph logits readback copy matches the direct-placement
    /// `CpuBackend::reference_emulating` graph), while an `Op::Copy` into a non-`Output` tensor or
    /// a non-trailing `Op::Copy` still changes `graph_id`.
    #[test]
    fn graph_id_ignores_only_trailing_output_copies() {
        use crate::graph::{Graph, Op};
        use crate::TensorDesc;
        let f32_64 = || TensorDesc::new(vec![64], DType::F32);
        let mut base = Graph::new();
        let x = base.internal(f32_64());
        let y = base.output(f32_64());
        let w = base.weight(TensorDesc::new(vec![64], DType::Q4K));
        let lin = |src, dst| Op::Linear {
            x: src,
            weight: w,
            dst,
            m: 1,
            in_f: 64,
            out_f: 1,
            w_off: 0,
        };
        base.push(lin(x, y));

        // 1. Trailing Op::Copy into an Output tensor keeps the exact same graph_id.
        let mut with_trailing_out = base.clone();
        let host_out = with_trailing_out.output(f32_64());
        with_trailing_out.push(Op::Copy {
            src: y,
            src_off: 0,
            dst: host_out,
            dst_off: 0,
            n: 64,
        });
        assert_eq!(
            graph_id(&base),
            graph_id(&with_trailing_out),
            "trailing Output Op::Copy must not change graph_id"
        );

        // 2. Trailing Op::Copy into an Internal (scratch) tensor changes graph_id.
        let mut with_scratch_copy = base.clone();
        let scratch = with_scratch_copy.internal(f32_64());
        with_scratch_copy.push(Op::Copy {
            src: y,
            src_off: 0,
            dst: scratch,
            dst_off: 0,
            n: 64,
        });
        assert_ne!(
            graph_id(&base),
            graph_id(&with_scratch_copy),
            "Op::Copy into Internal scratch must still change graph_id"
        );

        // 3. Non-trailing Op::Copy (even into Output, e.g. h_tap before LM head) changes graph_id.
        let mut with_mid_out_copy = Graph::new();
        let x2 = with_mid_out_copy.internal(f32_64());
        let y2 = with_mid_out_copy.output(f32_64());
        let w2 = with_mid_out_copy.weight(TensorDesc::new(vec![64], DType::Q4K));
        let tap_out = with_mid_out_copy.output(f32_64());
        with_mid_out_copy.push(Op::Copy {
            src: x2,
            src_off: 0,
            dst: tap_out,
            dst_off: 0,
            n: 64,
        });
        with_mid_out_copy.push(Op::Linear {
            x: x2,
            weight: w2,
            dst: y2,
            m: 1,
            in_f: 64,
            out_f: 1,
            w_off: 0,
        });
        assert_ne!(
            graph_id(&base),
            graph_id(&with_mid_out_copy),
            "non-trailing Output Op::Copy shifts op indices and must change graph_id"
        );
    }

    /// An op's lists do not depend on the order its tags arrived in.
    #[test]
    fn an_ops_lists_have_a_fixed_order() {
        let t = |part, prec: Option<Precision>, rounds, kv, kernel| DispatchTag {
            phase: Phase::Prefill,
            role: OpRole::Attention,
            op: "Attention",
            graph: 1,
            index: 2,
            part,
            prec,
            rounds,
            kv,
            kernel,
            router_row: false,
            order: None,
        };
        let attn = prec(Math::F16Operand, OpRole::Attention);
        let tags = [
            t(Part::Whole, Some(attn), None, Some(DType::Q8_0), "qk"),
            t(
                Part::Whole,
                None,
                Some(Rounds::ProbsF16),
                Some(DType::F16),
                "softmax",
            ),
            t(
                Part::Whole,
                None,
                Some(Rounds::KvDequantF16),
                Some(DType::Q8_0),
                "deq",
            ),
            t(Part::Whole, Some(attn), None, Some(DType::F16), "pv"),
        ];
        let mut rev = tags.to_vec();
        rev.reverse();
        let (a, b) = (
            PrecisionReport::from_tags(&tags, &[], &[]),
            PrecisionReport::from_tags(&rev, &[], &[]),
        );
        assert_eq!(a, b);
        let e = &a.prefill.ops[&(1, 2)];
        assert_eq!(e.math.iter().map(|m| m.2).collect::<Vec<_>>(), ["pv", "qk"]);
        assert_eq!(e.kv, vec![DType::F16, DType::Q8_0]);
    }

    const F32_WEIGHT: Precision = Precision::Linear {
        act: Act::F32,
        weight: Weight::F32,
        acc: Acc::F32,
    };

    /// Plan 23 S5i: a part is filed as the exempt router only when all three hold — its
    /// precision-table row marks it the router, its kernel allows only f32 activations with f32
    /// weights, and its `OpRole` is `OpRole::Router`. An int8-expert phase with such an f32
    /// router is not mixed; an f32 dense Linear over an F32-stored weight (even on the exact
    /// same router-marked kernel), and a router over one on a non-router kernel, are not routers
    /// but are exempt as F32-stored Linears; a router over a widened weight still mixes; a router
    /// declared int8 (or non-f32) conflicts; and `MoeFfn`'s `OpEntry::role` stays `Linear`
    /// regardless of tag arrival order.
    #[test]
    fn router_exemption_requires_all_three_conditions_and_non_f32_router_conflicts() {
        let mk = |index, role, op, part, prec, kernel, router_row| DispatchTag {
            phase: Phase::Prefill,
            role,
            op,
            graph: 1,
            index,
            part,
            prec: Some(prec),
            rounds: None,
            kv: None,
            kernel,
            router_row,
            order: None,
        };
        let router_ok = mk(
            0,
            OpRole::Router,
            "MoeFfn",
            Part::Router,
            F32_WEIGHT,
            "native_gemv_f32_mrow8_v4",
            true,
        );
        let experts_gu = mk(
            0,
            OpRole::Linear,
            "MoeFfn",
            Part::ExpertsGateUp,
            int8(PLAIN),
            "native_gemm_mmq_q4k_xp",
            false,
        );
        let experts_down = mk(
            0,
            OpRole::Linear,
            "MoeFfn",
            Part::ExpertsDown,
            int8(PLAIN),
            "native_gemm_mmq_q4k_xp",
            false,
        );
        let standalone_route = mk(
            1,
            OpRole::Router,
            "MoeRoute",
            Part::Whole,
            F32_WEIGHT,
            "native_gemv_f32_mrow8_v4",
            true,
        );

        // 1. Int8-expert phase + f32 router -> NOT mixed, no conflicts.
        let clean = PrecisionReport::from_tags(
            &[router_ok, experts_gu, experts_down, standalone_route],
            &[],
            &[],
        );
        assert!(router_ok.is_router_exempt());
        assert!(!router_ok.is_f32_weight_exempt());
        assert!(!router_ok.is_router_conflict());
        assert!(!clean.prefill.mixed(), "{clean}");
        assert!(!clean.mixed(), "{clean}");
        assert_eq!(clean.prefill.linear, vec![B32]);
        assert_eq!(clean.prefill.router, vec![Math::F32]);
        assert_eq!(
            clean.prefill.linear_kernels(),
            vec![(B32, "native_gemm_mmq_q4k_xp")]
        );
        assert_eq!(clean.prefill.effective(), Some(MathClass::Int8));
        assert!(clean.prefill.conflicts.is_empty(), "{clean}");
        assert!(clean.to_string().contains("; router F32;"), "{clean}");
        assert_eq!(clean.prefill.ops[&(1, 0)].role, OpRole::Linear);
        assert_eq!(clean.prefill.ops[&(1, 1)].role, OpRole::Router);
        // Tag order does not change `OpEntry::role` for `MoeFfn`.
        let rev = PrecisionReport::from_tags(
            &[standalone_route, experts_down, experts_gu, router_ok],
            &[],
            &[],
        );
        assert_eq!(clean, rev);

        // 2. Dense f32 Linear over an F32-stored weight on the EXACT SAME router-marked f32
        //    kernel -> not a router, but exempt as an F32-stored Linear: not mixed.
        let dense_f32 = mk(
            2,
            OpRole::Linear,
            "Linear",
            Part::Whole,
            F32_WEIGHT,
            "native_gemv_f32_mrow8_v4",
            true,
        );
        assert!(!dense_f32.is_router_exempt());
        assert!(dense_f32.is_f32_weight_exempt());
        assert!(!dense_f32.is_router_conflict());
        let with_dense =
            PrecisionReport::from_tags(&[router_ok, experts_gu, experts_down, dense_f32], &[], &[]);
        assert!(!with_dense.prefill.mixed(), "{with_dense}");
        assert!(with_dense.prefill.conflicts.is_empty(), "{with_dense}");
        assert_eq!(
            with_dense.prefill.linear_kernels(),
            vec![(B32, "native_gemm_mmq_q4k_xp")]
        );
        assert_eq!(
            with_dense.prefill.f32_weight,
            vec!["native_gemv_f32_mrow8_v4"]
        );

        // 3a. Router on a non-router kernel (condition 1 missing) -> not the exempt router, but
        //     its weight is stored F32, so it is exempt as an F32-stored Linear: not mixed.
        let unrouted_row = mk(
            0,
            OpRole::Router,
            "MoeFfn",
            Part::Router,
            F32_WEIGHT,
            "native_gemm_fma_f32",
            false,
        );
        assert!(!unrouted_row.is_router_exempt());
        assert!(unrouted_row.is_f32_weight_exempt());
        assert!(!unrouted_row.is_router_conflict());
        let r_unrouted =
            PrecisionReport::from_tags(&[unrouted_row, experts_gu, experts_down], &[], &[]);
        assert!(!r_unrouted.prefill.mixed(), "{r_unrouted}");
        assert!(r_unrouted.prefill.router.is_empty());
        assert_eq!(
            r_unrouted.prefill.linear_kernels(),
            vec![(B32, "native_gemm_mmq_q4k_xp")]
        );
        assert_eq!(r_unrouted.prefill.f32_weight, vec!["native_gemm_fma_f32"]);

        // 3b. Router with non-f32 weights (Widened, e.g. Q8_0/BF16, condition 2 missing) -> NOT exempt, mixed.
        let widened_router = mk(
            0,
            OpRole::Router,
            "MoeFfn",
            Part::Router,
            prec(Math::F32, OpRole::Router),
            "native_q8_0",
            false,
        );
        assert!(!widened_router.is_router_exempt());
        assert!(!widened_router.is_f32_weight_exempt());
        assert!(!widened_router.is_router_conflict());
        let r_widened =
            PrecisionReport::from_tags(&[widened_router, experts_gu, experts_down], &[], &[]);
        assert!(r_widened.prefill.mixed(), "{r_widened}");
        assert!(r_widened.prefill.router.is_empty());
        assert_eq!(
            r_widened.prefill.linear_kernels(),
            vec![(Math::F32, "native_q8_0"), (B32, "native_gemm_mmq_q4k_xp")]
        );

        // 4. Router declared int8 (on either a router row or an int8 row) -> CONFLICTS.
        for (router_row, kernel) in [
            (true, "native_gemv_f32_v4"),
            (false, "native_mmv_mrow_q4_0"),
        ] {
            let int8_router = mk(
                0,
                OpRole::Router,
                "MoeFfn",
                Part::Router,
                int8(PLAIN),
                kernel,
                router_row,
            );
            assert!(!int8_router.is_router_exempt());
            assert!(int8_router.is_router_conflict());
            let r = PrecisionReport::from_tags(&[int8_router, experts_gu, experts_down], &[], &[]);
            assert_eq!(r.prefill.conflicts, vec![(1, 0, Part::Router)], "{r}");
            assert!(r.prefill.router.is_empty());
        }

        // 5. Router declared f16-operand -> CONFLICTS; router_row with Weight::Widened -> CONFLICTS.
        let f16_router = mk(
            0,
            OpRole::Router,
            "MoeFfn",
            Part::Router,
            prec(Math::F16Operand, OpRole::Router),
            "native_gemm_f16",
            false,
        );
        assert!(f16_router.is_router_conflict());
        let widened_claimed_router = mk(
            0,
            OpRole::Router,
            "MoeFfn",
            Part::Router,
            prec(Math::F32, OpRole::Router),
            "native_gemv_f16_anyk",
            true,
        );
        assert!(!widened_claimed_router.is_router_exempt());
        assert!(widened_claimed_router.is_router_conflict());
        let r = PrecisionReport::from_tags(&[f16_router], &[], &[]);
        assert_eq!(r.prefill.conflicts, vec![(1, 0, Part::Router)]);
    }

    /// A dense Linear op of its own declaring `prec` on `kernel`.
    fn linear_tag(phase: Phase, prec: Precision, kernel: &'static str) -> DispatchTag {
        DispatchTag {
            prec: Some(prec),
            ..tag(phase, OpRole::Linear, None, kernel)
        }
    }

    /// The owner's decision of 2026-12-20: a Linear whose weight the file stores F32 (Bonsai-2's
    /// `ssm_alpha` / `ssm_beta`, which have no int8 form) computed in f32 beside int8 Linears does
    /// not mix the phase. It is kept out of `linear` and the mixed kernel list, counts toward the
    /// effective class, and its op keeps its F32 precision for the emulation.
    #[test]
    fn an_f32_stored_linear_beside_int8_linears_does_not_mix_the_phase() {
        let int8 = tag(Phase::Prefill, OpRole::Linear, Some(B32), "mmq");
        let f32_stored = linear_tag(Phase::Prefill, F32_WEIGHT, "native_gemv_f32_v4");
        assert!(f32_stored.is_f32_weight_exempt());
        let r = PrecisionReport::from_tags(&[int8, f32_stored], &[], &[]);
        assert!(!r.prefill.mixed(), "{r}");
        assert!(!r.mixed(), "{r}");
        assert_eq!(r.prefill.linear, vec![B32]);
        assert_eq!(r.prefill.linear_kernels(), vec![(B32, "mmq")]);
        assert_eq!(r.prefill.f32_weight, vec!["native_gemv_f32_v4"]);
        assert_eq!(r.prefill.effective(), Some(MathClass::Int8));
        assert_eq!(
            r.prefill.ops[&(0, f32_stored.index)].math,
            vec![(Part::Whole, F32_WEIGHT, "native_gemv_f32_v4")]
        );
        let text = r.to_string();
        assert!(text.contains("prefill: Int8; linear Int8/b32; f32-weight native_gemv_f32_v4;"));
        // A merged report keeps it out of `mixed` too.
        let mut merged = r.clone();
        merged.merge(&PrecisionReport::from_tags(&[f32_stored], &[], &[]));
        assert!(!merged.prefill.mixed(), "{merged}");
        assert_eq!(merged.prefill.f32_weight, vec!["native_gemv_f32_v4"]);

        // A phase whose only Linears are over F32-stored weights classifies as F32, not empty.
        let alone = PrecisionReport::from_tags(&[f32_stored], &[], &[]);
        assert!(!alone.prefill.is_empty());
        assert!(!alone.prefill.mixed());
        assert!(alone.prefill.linear.is_empty());
        assert_eq!(alone.prefill.effective(), Some(MathClass::F32));
    }

    /// Not covered by the exemption: a quantized weight (Qwen3.5's Q8_0 `ssm_alpha`) a kernel
    /// decodes to f32 because of a shape gate or a route mixes the phase, and so does an
    /// F32-stored weight computed in a narrower type than f32.
    #[test]
    fn an_f32_computed_linear_over_a_quantized_weight_still_mixes_the_phase() {
        let int8 = tag(Phase::Prefill, OpRole::Linear, Some(B32), "mmq");
        let widened = linear_tag(
            Phase::Prefill,
            prec(Math::F32, OpRole::Linear),
            "native_q8_0",
        );
        assert!(!widened.is_f32_weight_exempt());
        let r = PrecisionReport::from_tags(&[int8, widened], &[], &[]);
        assert!(r.prefill.mixed(), "{r}");
        assert!(r.prefill.f32_weight.is_empty());
        assert_eq!(
            r.prefill.linear_kernels(),
            vec![(Math::F32, "native_q8_0"), (B32, "mmq")]
        );
        let f16_on_f32 = Precision::Linear {
            act: Act::F16,
            weight: Weight::F16 { exact: false },
            acc: Acc::F32,
        };
        let narrowed = linear_tag(Phase::Prefill, f16_on_f32, "native_gemm_f16");
        assert!(!narrowed.is_f32_weight_exempt());
        let r = PrecisionReport::from_tags(&[int8, narrowed], &[], &[]);
        assert!(r.prefill.mixed(), "{r}");
    }

    #[test]
    fn classify_marks_moe_route_as_router_and_linear_and_moe_ffn_as_linear() {
        use crate::graph::{Graph, MoeGating, Op};
        use crate::TensorDesc;
        let mut g = Graph::new();
        let x = g.internal(TensorDesc::new(vec![1, 64], DType::F32));
        let w = g.weight(TensorDesc::new(vec![4, 64], DType::F32));
        let y = g.output(TensorDesc::new(vec![1, 4], DType::F32));
        let ids = g.output(TensorDesc::new(vec![1, 2], DType::F32));
        let lin = Op::Linear {
            x,
            weight: w,
            dst: y,
            m: 1,
            in_f: 64,
            out_f: 4,
            w_off: 0,
        };
        let route = Op::MoeRoute {
            router_x: x,
            router: w,
            exp_probs_b: None,
            dst_ids: ids,
            dst_scores: None,
            ne: 64,
            n_expert: 4,
            n_used: 2,
            gating: MoeGating::Softmax,
            n_expert_groups: 0,
            n_expert_groups_used: 0,
        };
        assert_eq!(
            classify(&g, &lin),
            Some((OpRole::Linear, "Linear", [None, None]))
        );
        assert_eq!(
            classify(&g, &route),
            Some((OpRole::Router, "MoeRoute", [None, None]))
        );
    }
}
