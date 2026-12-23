//! Plan 23's emulated reference: which roundings the CPU's reference mode applies, op by op, so
//! that it computes what a GPU run declared it computed (`infr_core::precision`), built from that
//! run's precision report ([`Emulation::from_report`]). The roundings themselves are
//! `infr_core::emulate`'s; [`CpuBackend::reference_emulating`](crate::CpuBackend::reference_emulating)
//! applies them.
//!
//! Emulated today: a Linear's activations (rounded to f16 or bf16, or through the GPU's int8
//! quantizer, decoded as its consumers read it) and its weights (rounded to the f16 or bf16
//! operand a kernel stages them as), for dense Linears, a routed-expert FFN's router and expert
//! parts and a lone router; a min-carrying weight's term against the quantizer's stored block
//! sum ([`MinSum::Stored`], added by the Linear and MoE arms); and the rounding of a KV store's
//! source; and an attention op's Q, K and V (rounded to f16 where the kernel reads them so), its
//! scores, its probabilities and its online softmax ([`AttnEmu`]). A dense int8 Linear whose
//! kernels all declared one order ([`ReduceOrder`]) computes its sum in that order, from the
//! quantizer's codes and the weight's, in the default [`SumOrder`] only.

mod int8_arm;

pub use crate::attn_emu::AttnEmu;
use crate::linear_tap::{uses_q8_32, ActSim};
use infr_core::emulate::order::ReduceOrder;
use infr_core::emulate::{self, Unsupported, LO_DIV};
use infr_core::graph::Graph;
use infr_core::precision::{
    classify, graph_id, Act, GraphForwards, Int8Block, Int8Quant, Int8Variant, MinSum, OpEntry,
    OpRole, Part, Phase, Precision, PrecisionReport, QRound, Round, Rounds, ScaleType, Weight,
};
use infr_core::DType;
use std::collections::{HashMap, HashSet};

/// What happens to a Linear's activations before its dot.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum ActEmu {
    /// Taken as they are.
    None,
    /// Rounded to f16 or bf16.
    Round(Round),
    /// Quantized by the GPU's int8 quantizer, then decoded as its consumers read them.
    Int8(Int8Quant),
    /// A quantizer for the CPU's quantized weights only (a candidate under study, or the
    /// production one: [`Emulation::cpu_production_int8`]): `q8` where the
    /// production CPU quantizes the activation in 256-element blocks, `q8_32` where it uses
    /// 32-element ones ([`uses_q8_32`]).
    Candidate { q8: ActSim, q8_32: ActSim },
}

/// How one Linear (or one part of a routed-expert FFN) is emulated.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct LinearEmu {
    pub act: ActEmu,
    /// What the decoded weight is rounded to.
    pub weight: Round,
    /// Where an int8 kernel takes the activation sum the weight's minimum multiplies.
    pub min: MinSum,
}

impl LinearEmu {
    /// The f32 reference: nothing rounded.
    pub const F32: LinearEmu = LinearEmu {
        act: ActEmu::None,
        weight: Round::None,
        min: MinSum::None,
    };

    /// `precision`, a Linear's declared precision, as an emulation.
    fn from_precision(precision: Precision) -> Result<LinearEmu, String> {
        let Precision::Linear { act, weight, .. } = precision else {
            return Err(format!("a Linear declared {precision:?}"));
        };
        let act = match act {
            Act::F32 => ActEmu::None,
            Act::F16 => ActEmu::Round(Round::F16),
            Act::Bf16 => ActEmu::Round(Round::Bf16),
            Act::Int8 { quant, .. } => {
                emulate::quantize(quant, &[0.0; emulate::BLOCK]).map_err(|e| e.to_string())?;
                ActEmu::Int8(quant)
            }
            Act::Fp8 => return Err("FP8 activations are not emulated".into()),
        };
        let min = match weight {
            Weight::Int8Codes { min } => min,
            _ => MinSum::None,
        };
        let weight = match weight {
            Weight::F32 | Weight::Widened | Weight::Int8Codes { .. } => Round::None,
            Weight::F16 { exact: false } => Round::F16,
            Weight::Bf16 { exact: false } => Round::Bf16,
            Weight::F16 { exact: true } | Weight::Bf16 { exact: true } => Round::None,
            Weight::Fp8 => return Err("FP8 weights are not emulated".into()),
        };
        Ok(LinearEmu { act, weight, min })
    }

    /// Whether this leaves a Linear on a weight of `dt` exactly as the reference computes it.
    pub(crate) fn is_identity(&self, dt: DType) -> bool {
        let act = match self.act {
            ActEmu::None => true,
            ActEmu::Candidate { .. } => is_float(dt),
            ActEmu::Round(_) | ActEmu::Int8(_) => false,
        };
        act && self.weight == Round::None && self.min == MinSum::None
    }

    /// Round `w`, a decoded weight row, to the operand the kernel staged it as.
    pub(crate) fn round_weights(&self, w: &mut [f32]) {
        if self.weight != Round::None {
            for v in w {
                *v = emulate::round(self.weight, *v);
            }
        }
    }

    /// `x`, activation rows of `in_f` elements for a weight of `dt`, as this emulation
    /// feeds them to the dot: `None` when it leaves them as they are.
    pub(crate) fn activations(
        &self,
        dt: DType,
        in_f: usize,
        x: &[f32],
    ) -> Result<Option<Vec<f32>>, Unsupported> {
        let rows = || x.chunks(in_f);
        Ok(Some(match self.act {
            ActEmu::None => return Ok(None),
            ActEmu::Round(r) => x.iter().map(|&v| emulate::round(r, v)).collect(),
            ActEmu::Int8(q) => {
                let mut out = Vec::with_capacity(x.len());
                for r in rows() {
                    out.extend(decode_int8(q, r)?);
                }
                out
            }
            ActEmu::Candidate { .. } if is_float(dt) => return Ok(None),
            ActEmu::Candidate { q8, q8_32 } => {
                let sim = if uses_q8_32(dt, in_f) { q8_32 } else { q8 };
                rows().flat_map(|r| sim.round_trip(r)).collect()
            }
        }))
    }

    /// What [`add_min_term`] adds to a Linear on a weight of `dt` whose activation rows of `in_f`
    /// elements are `x`: per row and 32-element block, the sum the kernel multiplies the block's
    /// minimum by less the sum of the decoded activations ([`Self::activations`]) the dot already
    /// multiplied it by. `None` where the two sums are one: a kernel that takes the decoded sum
    /// ([`MinSum::None`]), a format without a minimum per 32-element block (Q2_K's changes every
    /// 16 elements, and its kernels sum the codes), activations not quantized.
    pub(crate) fn min_corrections(
        &self,
        dt: DType,
        in_f: usize,
        x: &[f32],
    ) -> Result<Option<Vec<f32>>, String> {
        let (MinSum::Stored, ActEmu::Int8(q)) = (self.min, self.act) else {
            return Ok(None);
        };
        if !has_block_min(dt) {
            return Ok(None);
        }
        let mut out = Vec::with_capacity(x.len() / emulate::BLOCK);
        for row in x.chunks(in_f) {
            let e = emulate::quantize(q, row).map_err(|e| e.to_string())?;
            let decoded = decode_quantized(q, &e, row.len());
            for (b, blk) in decoded.chunks(emulate::BLOCK).enumerate() {
                let stored = e.min_sum(b).ok_or_else(|| {
                    format!("the quantizer {q:?} stores no block sum for a min term to read")
                })?;
                out.push(stored - blk.iter().sum::<f32>());
            }
        }
        Ok(Some(out))
    }
}

/// The formats whose minimum is one value per 32-element block: what [`add_min_term`] reads.
fn has_block_min(dt: DType) -> bool {
    matches!(dt, DType::Q4K | DType::Q5K | DType::Q4_1 | DType::Q5_1)
}

/// Add to `out`, one output of the weight row `wrow` (format `dt`, `in_f` elements) per
/// activation row, each 32-element block's minimum times that row's correction in `corr`
/// ([`LinearEmu::min_corrections`]): a dot over the decoded weight multiplies the minimum by the
/// decoded activations' sum, and the kernel by the sum it read instead.
pub(crate) fn add_min_term(dt: DType, wrow: &[u8], in_f: usize, corr: &[f32], out: &mut [f32]) {
    let mins = block_mins(dt, wrow, in_f);
    assert_eq!(
        mins.len() * emulate::BLOCK,
        in_f,
        "a {dt:?} row of {in_f} elements"
    );
    for (o, c) in out.iter_mut().zip(corr.chunks(mins.len())) {
        *o += mins.iter().zip(c).map(|(m, c)| m * c).sum::<f32>();
    }
}

/// Rows `p0..p0 + count` of `corr`, [`LinearEmu::min_corrections`] over rows of `in_f`
/// elements.
pub(crate) fn corr_rows(
    corr: &Option<Vec<f32>>,
    in_f: usize,
    p0: usize,
    count: usize,
) -> Option<&[f32]> {
    let per = in_f / emulate::BLOCK;
    corr.as_deref().map(|c| &c[p0 * per..(p0 + count) * per])
}

/// The minimum of each 32-element block of the weight row `wrow`, as its decode adds it
/// (`infr_gguf::dequant::expand_factored`'s `dmin·m`).
fn block_mins(dt: DType, wrow: &[u8], in_f: usize) -> Vec<f32> {
    let (qpb, bpb) = infr_core::decode_spec::block_layout(dt);
    let mut codes = vec![0u8; qpb];
    let mut scm = vec![0i16; qpb / 16 * 2];
    let mut mins = Vec::with_capacity(in_f / emulate::BLOCK);
    for blk in wrow.chunks(bpb).take(in_f / qpb) {
        let [_, dmin] = infr_gguf::dequant::factor_block(dt, blk, &mut codes, &mut scm);
        let dmin = dmin.to_f32();
        for pair in scm.chunks(4) {
            // A 32-element block is two 16-element runs; both carry its one minimum.
            debug_assert_eq!(pair[1], pair[3], "{dt:?}: one minimum per 32 elements");
            mins.push(dmin * f32::from(pair[1]));
        }
    }
    mins
}

/// The float weight formats, which the reference dots exactly and the CPU never quantizes
/// activations for.
fn is_float(dt: DType) -> bool {
    matches!(dt, DType::F32 | DType::F16 | DType::Bf16)
}

/// `row` through the GPU int8 quantizer `q`, as a consumer reads it back: each code times its
/// block's scale, plus a split block's outlier remainder in its lane and the two-code build's
/// second code.
pub fn decode_int8(q: Int8Quant, row: &[f32]) -> Result<Vec<f32>, Unsupported> {
    let e = emulate::quantize(q, row)?;
    Ok(decode_quantized(q, &e, row.len()))
}

/// `e`, a row of `n` elements quantized by `q`, decoded as [`decode_int8`] reads it.
fn decode_quantized(q: Int8Quant, e: &emulate::Quantized, n: usize) -> Vec<f32> {
    let block = match q.block {
        Int8Block::B32 => emulate::BLOCK,
        Int8Block::Row => n.max(1),
    };
    let mut out: Vec<f32> = e
        .codes
        .iter()
        .enumerate()
        .map(|(i, &c)| f32::from(c) * e.dact[i / block].abs())
        .collect();
    match q.variant {
        Int8Variant::Plain => {}
        Int8Variant::Outlier => {
            for (b, h) in e.hres.iter().enumerate() {
                if let Some((rem, lane)) = h {
                    out[b * block + *lane as usize] += rem;
                }
            }
        }
        Int8Variant::TwoCode => {
            for (i, &c) in e.qlo.iter().enumerate() {
                out[i] += f32::from(c) * e.dact[i / block].abs() / LO_DIV;
            }
        }
    }
    out
}

/// Every [`Part`], for a table that sets each.
const PARTS: [Part; 4] = [
    Part::Whole,
    Part::Router,
    Part::ExpertsGateUp,
    Part::ExpertsDown,
];

/// A new [`Part`] stops this compiling until it is added to [`PARTS`].
const _: () = match Part::Whole {
    Part::Whole | Part::Router | Part::ExpertsGateUp | Part::ExpertsDown => {}
};

/// One op of one phase: `(phase, graph id, op index)`.
type OpKey = (Phase, u64, u32);

/// One op of one phase as the table files it: `(phase, graph id, op index, forward)`, the forward
/// `None` for an op every forward of which the report filed alike and `Some` for one it filed
/// forward by forward ([`PhaseMath::forwards`](infr_core::precision::PhaseMath::forwards)).
type EntryKey = (Phase, u64, u32, Option<u32>);

/// `key`'s op and forward as the fingerprint writes them: an op filed for every forward as its
/// key alone.
fn key_text(key: EntryKey, part: Option<Part>) -> String {
    let (phase, graph, index, forward) = key;
    let op = match part {
        Some(part) => format!("{:?}", (phase, graph, index, part)),
        None => format!("{:?}", (phase, graph, index)),
    };
    match forward {
        Some(f) => format!("{op} forward {f}"),
        None => op,
    }
}

/// Why [`Emulation::from_report`] refuses a GPU run.
#[derive(Clone, Debug, PartialEq)]
pub enum Refusal {
    /// Ops with a precision conflict in the run (kernels declaring more than one precision for one
    /// part in one forward, or a router precision contract violation), which one table cannot
    /// reproduce: `(phase, graph, index, part)`.
    Conflicted(Vec<(Phase, u64, u32, Part)>),
    /// The run's report holds this many dispatches whose declared precision disagrees with what
    /// wrote their inputs: its declarations cannot be trusted.
    Inconsistent(usize),
    /// Ops the run ran a kernel for that carried no precision.
    Untagged(Vec<String>),
    /// An op whose declared precision this emulation does not reproduce.
    Unsupported {
        phase: Phase,
        graph: u64,
        index: u32,
        why: String,
    },
}

impl std::fmt::Display for Refusal {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Refusal::Conflicted(ops) => write!(
                f,
                "{} conflicted ops in one forward (multiple precisions or a router precision \
                 violation), first {:?}",
                ops.len(),
                ops.first()
            ),
            Refusal::Inconsistent(n) => {
                write!(f, "{n} dispatches disagree with what wrote their inputs")
            }
            Refusal::Untagged(ops) => write!(f, "ops ran untagged kernels: {ops:?}"),
            Refusal::Unsupported {
                phase,
                graph,
                index,
                why,
            } => write!(f, "{phase:?} op {index}@{graph:016x}: {why}"),
        }
    }
}

impl std::error::Error for Refusal {}

/// The f32 accumulation order, and for some orders the product contraction, of each emulated
/// Linear's dot over K. A GPU driver is free in both: it picks which f32 additions happen first,
/// and GLSL contracts `a * b + c` into an FMA unless the variable is `precise`. Every order here
/// is one such choice made on the same rounded operands: none changes a rounding the table asks
/// for.
///
/// Contraction differs between the two kinds. [`Self::Forward`] and [`Self::Reversed`] go through
/// the emulating backend's own dot (`Dots::dot`), which fuses each product into its accumulator
/// with an FMA; every other order goes through [`Self::explicit_dot`], which rounds each product
/// to f32 before it is added. So the set spans fused and unfused multiply-adds as well as
/// accumulation orders.
///
/// An order applies to the emulated Linear dots only: the Linears the emulating CPU backend
/// computes through its reference arm. Attention, the norms, the MoE router Linear
/// (`moe_router_emu`), the routed-expert Linears and the MLA, DeltaNet and indexer dots keep their
/// own sums. That is enough to move f16 roundings downstream: the Linear outputs differ in the
/// last f32 bits, and any value then rounded to f16 (a Q, K or V store, a KV cache write) lands
/// on the other side of a rounding boundary wherever the f32 value sat within an ulp of one, which
/// is the effect a GPU's own accumulation has on its run (plan 23 S9).
///
/// Where a table declares Int8 activations the dot is still over decoded f32 values, as every
/// emulated Linear's is, so the orders reorder that f32 dot and not the GPU's integer one.
///
/// The shadow gate's per-row order floor takes the spread of these orders for the float classes
/// and for `Int8` on a float KV cache. The emulated Int8 reference itself moves under such
/// reorderings (a reorder shifts quantized activations across code boundaries), so the Int8
/// `kl_max` limit has to include that spread, as the float classes' does; a defect smaller than
/// the spread at a row is not seen at that row. `Int8` with a quantized KV cache takes no floor,
/// for the reason the quantized-KV class takes none: the KV codes flip on rounding boundaries.
/// Plan 23 S9 and `docs/testing/gpu-tolerance.md` have the evidence and the measurements.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum SumOrder {
    /// What the emulating backend computes by default. For a quantized dtype, or a table that
    /// rounds anything, that is the reference arm's `Dots::dot`: eight independent accumulators
    /// over K, each lane's multiply fused into its add (`mul_add`), the lanes added at the end.
    /// For F32, F16 and BF16 weights under an identity table the Linear takes the production
    /// float arm instead, not the reference arm.
    #[default]
    Forward,
    /// The same `Dots::dot` over both operands reversed along K, so each lane and its chain of
    /// additions meet the elements in another order.
    Reversed,
    /// Pairwise (tree) summation of the K products, each rounded first: aligned balanced trees of
    /// the products, their partial sums added smallest block first (see `pairwise`).
    Pairwise,
    /// The `native_gemv` shape: 64 lanes, lane `t` takes the 32-element sub-blocks `t`, `t + 64`,
    /// ... into one accumulator (each sub-block's terms summed in order first), then a halving tree
    /// over the lanes (stride 32 down to 1).
    LaneTree64,
    /// Each 32-element sub-block summed in order, then the sub-block totals summed sequentially.
    Blocked32,
    /// Eight accumulators over `k mod 8`, then added left to right.
    Strided8,
}

/// Elements of one `native_gemv` sub-block ([`SumOrder::LaneTree64`], [`SumOrder::Blocked32`]).
const SUB_BLOCK: usize = 32;
/// Lanes of [`SumOrder::LaneTree64`].
const LANES: usize = 64;
/// Accumulators of [`SumOrder::Strided8`].
const STRIDES: usize = 8;

impl SumOrder {
    /// Every order, [`Self::Forward`] first: the set the shadow gate's per-row floor takes the
    /// spread of.
    pub const ALL: [SumOrder; 6] = [
        Self::Forward,
        Self::Reversed,
        Self::Pairwise,
        Self::LaneTree64,
        Self::Blocked32,
        Self::Strided8,
    ];

    /// Whether [`Self::explicit_dot`] computes this order's dot (every order but the two the
    /// emulating backend's own dot serves).
    pub fn is_explicit(self) -> bool {
        !matches!(self, Self::Forward | Self::Reversed)
    }

    /// `sum(a[i] * b[i])` in this order, in plain f32: each product is rounded to f32 on its own
    /// (a separate `*`, then `+`; Rust never contracts the pair into an FMA), then the products
    /// are added in the order's shape. `None` for [`Self::Forward`] and [`Self::Reversed`], which
    /// the emulating backend computes with its own dot (the second over reversed operands).
    pub fn explicit_dot(self, a: &[f32], b: &[f32]) -> Option<f32> {
        debug_assert_eq!(a.len(), b.len());
        let prod = |i: usize| a[i] * b[i];
        let block = |s: usize| {
            let end = ((s + 1) * SUB_BLOCK).min(a.len());
            (s * SUB_BLOCK..end).fold(0f32, |acc, i| acc + prod(i))
        };
        let blocks = a.len().div_ceil(SUB_BLOCK);
        Some(match self {
            Self::Forward | Self::Reversed => return None,
            Self::Pairwise => pairwise(a, b),
            Self::LaneTree64 => {
                let mut lane = [0f32; LANES];
                for s in 0..blocks {
                    lane[s % LANES] += block(s);
                }
                let mut stride = LANES / 2;
                while stride > 0 {
                    for i in 0..stride {
                        lane[i] += lane[i + stride];
                    }
                    stride /= 2;
                }
                lane[0]
            }
            Self::Blocked32 => (0..blocks).fold(0f32, |acc, s| acc + block(s)),
            Self::Strided8 => {
                let mut acc = [0f32; STRIDES];
                for i in 0..a.len() {
                    acc[i % STRIDES] += prod(i);
                }
                acc.iter().skip(1).fold(acc[0], |t, &x| t + x)
            }
        })
    }
}

/// [`SumOrder::Pairwise`]: the products of `a` and `b` summed as aligned balanced trees, with no
/// allocation. Product `i` is added to its left neighbour whenever `i` is odd, the pair's sum to
/// its own neighbour whenever `i >> 1` is odd, and so on, so each aligned block of `2^l` products
/// is a balanced tree; the blocks left over (one per set bit of the length, the largest first)
/// are then added from the last, smallest block back to the first: `b_0 + (b_1 + (... + b_last))`.
/// For a power-of-two length this is the one balanced tree.
fn pairwise(a: &[f32], b: &[f32]) -> f32 {
    // One partial sum per level; a length below `2^usize::BITS` never uses more.
    let mut level = [0f32; usize::BITS as usize];
    for i in 0..a.len() {
        let mut v = a[i] * b[i];
        let mut l = 0;
        let mut done = i;
        while done & 1 == 1 {
            v += level[l];
            done >>= 1;
            l += 1;
        }
        level[l] = v;
    }
    let mut total: Option<f32> = None;
    for (l, &partial) in level.iter().enumerate() {
        if (a.len() >> l) & 1 == 1 {
            total = Some(total.map_or(partial, |t| partial + t));
        }
    }
    total.unwrap_or(0.0)
}

/// The roundings an emulated reference applies, by op.
#[derive(Clone, Debug, Default)]
pub struct Emulation {
    /// The order of every emulated Linear's sum over K: [`Self::with_sum_order`].
    sum_order: SumOrder,
    /// Each Linear's, and each part of a routed-expert FFN's, emulation.
    linears: HashMap<(EntryKey, Part), LinearEmu>,
    /// The orders the GPU's kernels of each op and part were declared to sum in, ascending, for
    /// those that declared one.
    orders: HashMap<(EntryKey, Part), Vec<ReduceOrder>>,
    /// The order each dense Linear the emulation computes as its kernels do is computed in: one
    /// every kernel that did its arithmetic declared ([`int8_arm::declared_by_all`]).
    computed: HashMap<EntryKey, ReduceOrder>,
    /// The order every dense Linear of a uniform table computes in:
    /// [`Self::with_uniform_order`].
    uniform_order: Option<ReduceOrder>,
    /// Each KV store's source rounding.
    kv_source: HashMap<EntryKey, Round>,
    /// Every op the report filed.
    known: HashSet<OpKey>,
    /// The forwards, ascending, that filed each op the report filed forward by forward.
    by_forward: HashMap<OpKey, Vec<u32>>,
    /// The forwards the GPU run executed of each graph whose ops the report filed, by phase and
    /// graph: what the emulated run's own forwards are held to.
    graph_forwards: HashMap<(Phase, u64), GraphForwards>,
    /// One emulation for every Linear (by part) and KV store, ahead of the maps:
    /// [`Self::uniform_by_part`].
    uniform: Option<(HashMap<Part, LinearEmu>, Round)>,
    /// Each attention op's emulation.
    attention: HashMap<EntryKey, AttnEmu>,
    /// The emulation of every attention op, ahead of the map: [`Self::with_attention`].
    uniform_attention: Option<AttnEmu>,
}

impl Emulation {
    /// The emulation of the GPU run `report` describes, or why it cannot be one.
    pub fn from_report(report: &PrecisionReport) -> Result<Emulation, Refusal> {
        let conflicts: Vec<_> = report.conflicts().collect();
        if !conflicts.is_empty() {
            return Err(Refusal::Conflicted(conflicts));
        }
        let inconsistent = report.inconsistent().count();
        if inconsistent > 0 {
            return Err(Refusal::Inconsistent(inconsistent));
        }
        let untagged: Vec<String> = report
            .untagged()
            .map(|(p, role, op, kernel)| format!("{p:?} {role:?} {op} {kernel:?}"))
            .collect();
        if !untagged.is_empty() {
            return Err(Refusal::Untagged(untagged));
        }
        let mut e = Emulation::default();
        for phase in [Phase::Prefill, Phase::Decode] {
            let p = report.phase(phase);
            for &(graph, index) in p.ops.keys() {
                e.known.insert((phase, graph, index));
            }
            for &(graph, index, forward) in p.forwards.keys() {
                e.by_forward
                    .entry((phase, graph, index))
                    .or_default()
                    .push(forward);
            }
            for (&graph, f) in &p.graph_forwards {
                if p.ops.keys().any(|&(g, _)| g == graph) {
                    e.graph_forwards.insert((phase, graph), f.clone());
                }
            }
            let whole: Vec<(EntryKey, &OpEntry)> = p
                .ops
                .iter()
                .filter(|(&(g, i), _)| !e.by_forward.contains_key(&(phase, g, i)))
                .map(|(&(g, i), op)| ((phase, g, i, None), op))
                .collect();
            let forwards = p
                .forwards
                .iter()
                .map(|(&(g, i, f), op)| ((phase, g, i, Some(f)), op));
            for (key, op) in whole.into_iter().chain(forwards) {
                e.file(key, op)?;
            }
        }
        Ok(e)
    }

    /// File `op`, the report's entry for `key`, in the table.
    fn file(&mut self, key: EntryKey, op: &OpEntry) -> Result<(), Refusal> {
        let (phase, graph, index, _) = key;
        let unsupported = |why: String| Refusal::Unsupported {
            phase,
            graph,
            index,
            why,
        };
        for &(part, order, _) in &op.orders {
            let filed = self.orders.entry((key, part)).or_default();
            if let Err(at) = filed.binary_search(&order) {
                filed.insert(at, order);
            }
        }
        match op.role {
            OpRole::Linear | OpRole::Router => {
                if let Some(order) = int8_arm::declared_by_all(op) {
                    self.computed.insert(key, order);
                }
                for &(part, precision, _) in &op.math {
                    let l = LinearEmu::from_precision(precision).map_err(unsupported)?;
                    if op.name != "Linear" && l.weight != Round::None {
                        return Err(unsupported(format!(
                            "{} rounds its {part:?} weights to {:?}, which the expert \
                             and router decode does not emulate",
                            op.name, l.weight
                        )));
                    }
                    self.linears.insert((key, part), l);
                }
            }
            OpRole::KvWrite => {
                let srcs: HashSet<Round> = op
                    .rounds
                    .iter()
                    .filter_map(|(r, _)| match r {
                        Rounds::Kv { src, .. } => Some(*src),
                        _ => None,
                    })
                    .collect();
                let mut srcs = srcs.into_iter();
                match (srcs.next(), srcs.next()) {
                    (None, _) => {}
                    (Some(src), None) => {
                        self.kv_source.insert(key, src);
                    }
                    (Some(_), Some(_)) => {
                        return Err(unsupported(
                            "the KV store rounds its source two ways".into(),
                        ))
                    }
                }
            }
            OpRole::Attention => {
                let mut declared = op.math.iter().map(|&(_, p, _)| p);
                let first = declared
                    .next()
                    .ok_or_else(|| unsupported("declared no precision".into()))?;
                if declared.any(|p| p != first) {
                    return Err(unsupported("the attention declared two precisions".into()));
                }
                let a = AttnEmu::from_precision(op.name, first, &op.rounds, &op.kv)
                    .map_err(unsupported)?;
                self.attention.insert(key, a);
            }
        }
        Ok(())
    }

    /// The table as text, field by field and sorted, so that two tables that round alike read
    /// alike and two that differ anywhere read differently: what a cache of runs on this
    /// emulation keys by. An op filed forward by forward writes each forward's entry with its
    /// number, an op filed for every forward writes no forward, and each graph the GPU run
    /// counted writes its forward count and replayed forwards. It is built from the logical
    /// entries, never from the maps' iteration order or their memory. The graph ids it holds
    /// hash through `DefaultHasher`, which std does not keep stable across Rust releases: a
    /// toolchain change can only make a cache keyed by this miss, never serve the wrong run.
    pub fn fingerprint(&self) -> String {
        let mut lines: Vec<String> = Vec::new();
        lines.extend(
            self.linears
                .iter()
                .map(|(&(k, part), v)| format!("linear {} {v:?}", key_text(k, Some(part)))),
        );
        lines.extend(
            self.kv_source
                .iter()
                .map(|(&k, v)| format!("kv {} {v:?}", key_text(k, None))),
        );
        // A line only where an order was filed, so a table with none keeps the text it had before
        // the orders existed. It says whether the emulation computes in the order, which the
        // orders filed do not: a kernel of the part may have declared none.
        lines.extend(self.orders.iter().map(|(&(k, part), v)| {
            let computed = part == Part::Whole && self.computed.contains_key(&k);
            let computed = if computed { " computed" } else { "" };
            format!("order {} {v:?}{computed}", key_text(k, Some(part)))
        }));
        lines.extend(self.known.iter().map(|k| format!("known {k:?}")));
        lines.extend(self.graph_forwards.iter().map(|((phase, graph), f)| {
            format!(
                "forwards {:?} run {} replayed {:?}",
                (phase, graph),
                f.run,
                f.replayed
            )
        }));
        lines.extend(
            self.attention
                .iter()
                .map(|(&k, v)| format!("attention {} {v:?}", key_text(k, None))),
        );
        if let Some((parts, kv)) = &self.uniform {
            lines.extend(parts.iter().map(|(p, v)| format!("uniform {p:?} {v:?}")));
            lines.push(format!("uniform kv {kv:?}"));
        }
        if let Some(o) = &self.uniform_order {
            lines.push(format!("uniform order {o:?} computed"));
        }
        if let Some(a) = &self.uniform_attention {
            lines.push(format!("uniform attention {a:?}"));
        }
        // Only the non-default order is written, so a table's fingerprint (and every cache entry
        // keyed by it) stays what it was before the order existed.
        if self.sum_order != SumOrder::Forward {
            lines.push(format!("sum_order {:?}", self.sum_order));
        }
        lines.sort();
        lines.join("\n")
    }

    /// The production CPU's own int8 activations as an emulation: every quantized-weight Linear
    /// (and every part of a routed-expert FFN) takes the activation quantizer the production
    /// backend feeds that weight's format ([`ActSim::CPU_Q8`], [`ActSim::CPU_Q8_32`]), float weights
    /// stay as they are, and nothing else is rounded. The reference this builds computes what
    /// production does up to the order of each dot's sum (plan 23 S4); the CPU backend files no
    /// precision report of its own, so this table is where its int8 path declares itself.
    pub fn cpu_production_int8() -> Emulation {
        Self::uniform(
            LinearEmu {
                act: ActEmu::Candidate {
                    q8: ActSim::CPU_Q8,
                    q8_32: ActSim::CPU_Q8_32,
                },
                weight: Round::None,
                min: MinSum::None,
            },
            Round::None,
        )
    }

    /// Canonical, device-independent emulation table for a Plan 23 data-type profile
    /// ([`DataTypeProfile`]).
    pub fn for_profile(profile: DataTypeProfile) -> Emulation {
        profile.emulation()
    }

    /// One emulation for every Linear (and every part of every routed-expert FFN) and one source
    /// rounding for every KV store, whatever graph or phase they are in.
    pub fn uniform(linear: LinearEmu, kv_source: Round) -> Emulation {
        Self::uniform_by_part(|_| linear, kv_source)
    }

    /// [`Self::uniform`] with each part's emulation `linear(part)`: a dense Linear is
    /// [`Part::Whole`], and a lone router (`Op::MoeRoute`) takes [`Part::Router`] like a
    /// routed-expert FFN's router.
    pub fn uniform_by_part(linear: impl Fn(Part) -> LinearEmu, kv_source: Round) -> Emulation {
        Emulation {
            uniform: Some((PARTS.iter().map(|&p| (p, linear(p))).collect(), kv_source)),
            ..Emulation::default()
        }
    }

    /// Which of the report's entries for the op at `index` of `graph` in `phase` answers for the
    /// forward numbered `forward`, as this table takes it: `Some(Some(f))` for the one forward
    /// `f` filed ([`PhaseMath::forwards`](infr_core::precision::PhaseMath::forwards): the forward
    /// itself, or for a replayed one the last before it that filed the op), `Some(None)` for the
    /// entry every forward shares, `None` where no forward the run filed answers for it and an
    /// emulated run is refused.
    pub fn filed_forward(
        &self,
        phase: Phase,
        graph: u64,
        index: u32,
        forward: u32,
    ) -> Option<Option<u32>> {
        self.entry_key((phase, graph, index), forward)
            .map(|(.., filed)| filed)
    }

    /// The key the table files `op` under in the forward numbered `forward` of its graph and
    /// phase: the op's own for an op filed for every forward; for one filed forward by forward,
    /// that forward's, or for a forward the GPU replayed from a recording (it filed nothing, and
    /// ran what that recording's forward ran) the last forward before it that filed the op.
    /// `None` when neither holds: no forward the run filed answers for this one.
    fn entry_key(&self, op: OpKey, forward: u32) -> Option<EntryKey> {
        let (phase, graph, index) = op;
        let Some(filed) = self.by_forward.get(&op) else {
            return Some((phase, graph, index, None));
        };
        let at = |f| Some((phase, graph, index, Some(f)));
        if filed.binary_search(&forward).is_ok() {
            return at(forward);
        }
        let replayed = self
            .graph_forwards
            .get(&(phase, graph))
            .is_some_and(|f| f.replayed.binary_search(&forward).is_ok());
        if !replayed {
            return None;
        }
        let before = filed.partition_point(|&f| f < forward);
        before.checked_sub(1).and_then(|i| at(filed[i]))
    }

    /// An error when the forward numbered `forward` of `graph` in `phase` is one the GPU run
    /// never executed: the emulated run has run more forwards of the graph than the run it
    /// emulates, so its numbering no longer matches the run's.
    pub(crate) fn check_forward(
        &self,
        phase: Phase,
        graph: u64,
        forward: u32,
    ) -> Result<(), String> {
        match self.graph_forwards.get(&(phase, graph)) {
            Some(f) if forward >= f.run => Err(format!(
                "the emulated run reached {phase:?} forward {forward} of graph {graph:016x}, \
                 which the GPU run ran {} times",
                f.run
            )),
            _ => Ok(()),
        }
    }

    /// An error unless the emulated run executed, of every graph the GPU run counted, as many
    /// forwards as the GPU run did (`ran`, by phase and graph): one short means the two runs'
    /// forwards were not the same forwards. A table made without counts
    /// ([`PrecisionReport::from_tags`]) holds nothing to check.
    pub(crate) fn check_forwards_run(
        &self,
        ran: &HashMap<(Phase, u64), u32>,
    ) -> Result<(), String> {
        let mut short: Vec<String> = self
            .graph_forwards
            .iter()
            .filter_map(|(&(phase, graph), f)| {
                let n = ran.get(&(phase, graph)).copied().unwrap_or(0);
                (n != f.run)
                    .then(|| format!("{phase:?} graph {graph:016x}: GPU {}, emulated {n}", f.run))
            })
            .collect();
        short.sort();
        if short.is_empty() {
            Ok(())
        } else {
            Err(format!(
                "the emulated run did not execute the GPU run's forwards: {}",
                short.join("; ")
            ))
        }
    }

    /// How the op at `index` of a graph with id `graph`, in the forward numbered `forward` of
    /// that graph in `phase`, emulates `part`; `None` when the report filed no precision for that
    /// part, which a backend about to compute it must refuse: [`Self::check_graph`] checks ops,
    /// not their parts.
    pub(crate) fn linear(
        &self,
        phase: Phase,
        graph: u64,
        forward: u32,
        index: u32,
        part: Part,
    ) -> Option<LinearEmu> {
        match &self.uniform {
            Some((parts, _)) => Some(parts[&part]),
            None => {
                let key = self.entry_key((phase, graph, index), forward)?;
                self.linears.get(&(key, part)).copied()
            }
        }
    }

    /// How a lone router (`Op::MoeRoute`) at `index` of `graph`, in its forward numbered
    /// `forward` in `phase`, is emulated: on a uniform table it takes [`Part::Router`] (matching
    /// `Op::MoeFfn`'s router and plan 23 S5i's router contract); on a precision-report table it
    /// reads the op's filed [`Part::Whole`] row.
    pub(crate) fn router(
        &self,
        phase: Phase,
        graph: u64,
        forward: u32,
        index: u32,
    ) -> Option<LinearEmu> {
        match &self.uniform {
            Some((parts, _)) => Some(parts[&Part::Router]),
            None => {
                let key = self.entry_key((phase, graph, index), forward)?;
                self.linears.get(&(key, Part::Whole)).copied()
            }
        }
    }

    /// The rounding the KV store at `index` applies to its source in the forward numbered
    /// `forward` of its graph in `phase`.
    pub(crate) fn kv_source(&self, phase: Phase, graph: u64, forward: u32, index: u32) -> Round {
        match &self.uniform {
            Some((_, r)) => *r,
            None => self
                .entry_key((phase, graph, index), forward)
                .and_then(|key| self.kv_source.get(&key).copied())
                .unwrap_or(Round::None),
        }
    }

    /// This table with every emulated Linear's dot summed in `order` ([`SumOrder`]).
    pub fn with_sum_order(self, order: SumOrder) -> Emulation {
        Emulation {
            sum_order: order,
            ..self
        }
    }

    /// A uniform table with every dense Linear computed in `order`, as a table made from a
    /// report computes those whose kernels declared one: each must then take int8 activations
    /// over a weight the int8 arm reads, or its execution is refused.
    pub fn with_uniform_order(self, order: ReduceOrder) -> Emulation {
        Emulation {
            uniform_order: Some(order),
            ..self
        }
    }

    /// Whether any Linear is computed in a declared order, in the default [`SumOrder`].
    pub fn computes_declared_orders(&self) -> bool {
        !self.computed.is_empty() || self.uniform_order.is_some()
    }

    /// This table with every Linear on the f32 dot of its decoded activations, whatever order
    /// was declared: what the shadow gate's order floor takes its sum orders over. Its
    /// fingerprint differs from that of the table it came from wherever that one computed in an
    /// order.
    pub fn without_declared_orders(mut self) -> Emulation {
        self.computed.clear();
        self.uniform_order = None;
        self
    }

    /// The order the emulated Linears sum in.
    pub fn sum_order(&self) -> SumOrder {
        self.sum_order
    }

    /// [`Self::uniform`] and the like, with `attention` emulating every attention op.
    pub fn with_attention(self, attention: AttnEmu) -> Emulation {
        Emulation {
            uniform_attention: Some(attention),
            ..self
        }
    }

    /// How the attention op at `index` of a graph with id `graph`, in the forward numbered
    /// `forward` of that graph in `phase`, is emulated; `None` when the report filed no attention
    /// there, which a backend about to compute it must refuse. A table of [`Self::uniform`] and
    /// the like answers [`AttnEmu::F32`] for an op [`Self::with_attention`] did not set.
    pub(crate) fn attention(
        &self,
        phase: Phase,
        graph: u64,
        forward: u32,
        index: u32,
    ) -> Option<AttnEmu> {
        match (&self.uniform, self.uniform_attention) {
            (_, Some(a)) => Some(a),
            (Some(_), None) => Some(AttnEmu::F32),
            (None, None) => {
                let key = self.entry_key((phase, graph, index), forward)?;
                self.attention.get(&key).copied()
            }
        }
    }

    /// An error naming the first op of `g` (a graph run in `phase`) the report files ops like
    /// but did not file, which says the CPU built another graph than the GPU ran.
    pub(crate) fn check_graph(&self, phase: Phase, g: &Graph) -> Result<u64, String> {
        let id = graph_id(g);
        if self.uniform.is_some() {
            return Ok(id);
        }
        for (index, op) in g.ops.iter().enumerate() {
            if let Some((_, name, _)) = classify(g, op) {
                if !self.known.contains(&(phase, id, index as u32)) {
                    return Err(format!(
                        "the emulated GPU run filed no {name} at {phase:?} op {index} of graph \
                         {id:016x}: the CPU built another graph than the GPU ran"
                    ));
                }
            }
        }
        Ok(id)
    }
}

/// The default GPU 32-element block plain int8 activation quantizer (`Q8_PLAIN`), with f16
/// scales and stored block sums, matching `quant_q8.comp`.
const PROFILE_Q8_PLAIN: Int8Quant = Int8Quant {
    block: Int8Block::B32,
    variant: Int8Variant::Plain,
    scale: ScaleType::F16,
    rounding: QRound::TiesEven,
};

/// Canonical, device-independent data-type profiles representing Plan 23's compute and KV
/// precision classes (excluding FP8 until `infr_core::emulate` emulates FP8). Each profile builds
/// a deterministic [`Emulation`] (reusing `infr_core::emulate` and
/// [`CpuBackend::reference_emulating`](crate::CpuBackend::reference_emulating)) and specifies any
/// KV cache storage override needed to measure its offset from the f32 CPU reference.
///
/// Every profile keeps [`Part::Router`] at [`LinearEmu::F32`], matching Plan 23 S5i's router
/// precision contract. Profiles that use the default f16 KV cache leave `AttnEmu::k` and `v` as
/// [`Round::None`] because the cache already stores f16 (matching `KvRead::Stored` in
/// `infr-vulkan` and keeping in-place f16 KV reads fast); profiles with a `q8_0` KV cache round
/// K/V to f16 before quantizing (`kv_source = Round::F16`) and on read (`AttnEmu::k/v = F16`),
/// matching `quant_kv` and `KvRead::F16Inline` / `Rounds::KvDequantF16`.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub enum DataTypeProfile {
    /// Pure f32 reference anchor: no roundings beyond the CPU reference itself.
    F32,
    /// Cooperative-matrix float tier: f16 GEMM operands and f16 attention Q and P (on the default
    /// f16 KV cache), f32 accumulation.
    F16Operand,
    /// BFloat16 operand tier: bf16 GEMM operands and f16 attention Q (on the default f16 KV
    /// cache), f32 accumulation.
    Bf16Operand,
    /// Default GPU int8 tier: 32-element block plain int8 activations with f16 scales and stored
    /// block sums (`MinSum::Stored`), f32 router, f16 attention Q.
    Int8,
    /// 8-bit KV cache (`q8_0`) add-on over f32 compute: K and V rounded to f16 before `q8_0`
    /// quantization and read back rounded to f16, with f16 attention Q.
    Kv8,
}

impl DataTypeProfile {
    /// Every canonical profile, in stable report order.
    pub const ALL: [DataTypeProfile; 5] = [
        DataTypeProfile::F32,
        DataTypeProfile::F16Operand,
        DataTypeProfile::Bf16Operand,
        DataTypeProfile::Int8,
        DataTypeProfile::Kv8,
    ];

    /// The profile's stable kebab-case name, as written in generated offset reports.
    pub const fn name(self) -> &'static str {
        match self {
            DataTypeProfile::F32 => "f32",
            DataTypeProfile::F16Operand => "f16-operand",
            DataTypeProfile::Bf16Operand => "bf16-operand",
            DataTypeProfile::Int8 => "int8",
            DataTypeProfile::Kv8 => "kv8",
        }
    }

    /// Parse a profile from its canonical [`name`](Self::name).
    pub fn from_name(name: &str) -> Option<Self> {
        Self::ALL.into_iter().find(|p| p.name() == name)
    }

    /// The KV cache `(K, V)` storage dtype override for this profile, or `None` for the default
    /// f16 KV cache.
    pub const fn kv_dtype(self) -> Option<(DType, DType)> {
        match self {
            DataTypeProfile::Kv8 => Some((DType::Q8_0, DType::Q8_0)),
            DataTypeProfile::F32
            | DataTypeProfile::F16Operand
            | DataTypeProfile::Bf16Operand
            | DataTypeProfile::Int8 => None,
        }
    }

    /// The KV cache `(K, V)` format names as `kv_types` takes them, or `None` for the default
    /// f16 KV cache.
    pub const fn kv_names(self) -> Option<(&'static str, &'static str)> {
        match self {
            DataTypeProfile::Kv8 => Some(("q8_0", "q8_0")),
            DataTypeProfile::F32
            | DataTypeProfile::F16Operand
            | DataTypeProfile::Bf16Operand
            | DataTypeProfile::Int8 => None,
        }
    }

    /// Build the canonical [`Emulation`] table for this profile.
    pub fn emulation(self) -> Emulation {
        let round_linear = |r: Round| {
            move |part: Part| match part {
                Part::Whole => LinearEmu {
                    act: ActEmu::Round(r),
                    weight: r,
                    min: MinSum::None,
                },
                Part::Router => LinearEmu::F32,
                Part::ExpertsGateUp | Part::ExpertsDown => LinearEmu {
                    act: ActEmu::Round(r),
                    weight: Round::None,
                    min: MinSum::None,
                },
            }
        };
        let int8_linear = |part: Part| match part {
            Part::Router => LinearEmu::F32,
            Part::Whole | Part::ExpertsGateUp | Part::ExpertsDown => LinearEmu {
                act: ActEmu::Int8(PROFILE_Q8_PLAIN),
                weight: Round::None,
                min: MinSum::Stored,
            },
        };
        let attn_q_f16 = AttnEmu {
            q: Round::F16,
            ..AttnEmu::F32
        };
        let attn_f16_op = AttnEmu {
            q: Round::F16,
            p: Round::F16,
            ..AttnEmu::F32
        };
        let attn_kv8 = AttnEmu {
            q: Round::F16,
            k: Round::F16,
            v: Round::F16,
            ..AttnEmu::F32
        };
        match self {
            DataTypeProfile::F32 => Emulation::uniform_by_part(|_| LinearEmu::F32, Round::None)
                .with_attention(AttnEmu::F32),
            DataTypeProfile::F16Operand => {
                Emulation::uniform_by_part(round_linear(Round::F16), Round::None)
                    .with_attention(attn_f16_op)
            }
            DataTypeProfile::Bf16Operand => {
                Emulation::uniform_by_part(round_linear(Round::Bf16), Round::None)
                    .with_attention(attn_q_f16)
            }
            DataTypeProfile::Int8 => {
                Emulation::uniform_by_part(int8_linear, Round::None).with_attention(attn_q_f16)
            }
            DataTypeProfile::Kv8 => {
                Emulation::uniform_by_part(|_| LinearEmu::F32, Round::F16).with_attention(attn_kv8)
            }
        }
    }

    /// Deterministic, sorted, human-readable lines describing every rounding and KV storage
    /// override of this profile: any change to the profile's emulation or KV dtype changes these
    /// lines.
    pub fn spec_lines(self) -> Vec<String> {
        let mut lines: Vec<String> = self
            .emulation()
            .fingerprint()
            .lines()
            .map(str::to_string)
            .collect();
        let kv_line = match self.kv_names() {
            Some((k, v)) => format!("kv_cache {k}/{v}"),
            None => "kv_cache default".to_string(),
        };
        lines.push(kv_line);
        lines.sort();
        lines
    }

    /// [`Self::spec_lines`] joined with newlines, for hashing into a profile fingerprint.
    pub fn spec_fingerprint(self) -> String {
        self.spec_lines().join("\n")
    }
}

impl std::fmt::Display for DataTypeProfile {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(self.name())
    }
}

#[cfg(test)]
#[path = "emulation/emulation_tests.rs"]
mod tests;
