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
//! scores, its probabilities and its online softmax ([`AttnEmu`]).

pub use crate::attn_emu::AttnEmu;
use crate::linear_tap::{uses_q8_32, ActSim};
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
        match op.role {
            OpRole::Linear | OpRole::Router => {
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
mod tests {
    use super::*;
    use infr_core::precision::{Acc, DispatchTag, Inconsistent, KvRead, Untagged};

    const PLAIN: Int8Quant = Int8Quant {
        block: Int8Block::B32,
        variant: Int8Variant::Plain,
        scale: ScaleType::F16,
        rounding: QRound::TiesEven,
    };

    fn linear(act: Act, weight: Weight) -> Precision {
        Precision::Linear {
            act,
            weight,
            acc: Acc::F32,
        }
    }

    fn tag(
        phase: Phase,
        role: OpRole,
        op: &'static str,
        index: u32,
        part: Part,
        prec: Option<Precision>,
        rounds: Option<Rounds>,
    ) -> DispatchTag {
        DispatchTag {
            phase,
            role,
            op,
            graph: 7,
            index,
            part,
            prec,
            rounds,
            kv: None,
            kernel: "k",
            router_row: false,
        }
    }

    fn report(tags: &[DispatchTag]) -> PrecisionReport {
        PrecisionReport::from_tags(tags, &[], &[])
    }

    #[test]
    fn a_report_becomes_a_table_by_phase_graph_index_and_part() {
        let int8 = linear(
            Act::Int8 {
                quant: PLAIN,
                fused: false,
            },
            Weight::Int8Codes { min: MinSum::None },
        );
        let f16 = linear(Act::F16, Weight::F16 { exact: false });
        let r = report(&[
            tag(
                Phase::Prefill,
                OpRole::Linear,
                "Linear",
                3,
                Part::Whole,
                Some(f16),
                None,
            ),
            tag(
                Phase::Decode,
                OpRole::Linear,
                "Linear",
                3,
                Part::Whole,
                Some(int8),
                None,
            ),
            tag(
                Phase::Decode,
                OpRole::Linear,
                "MoeFfn",
                5,
                Part::ExpertsDown,
                Some(int8),
                None,
            ),
            tag(
                Phase::Decode,
                OpRole::KvWrite,
                "WriteKv",
                4,
                Part::Whole,
                None,
                Some(Rounds::Kv {
                    src: Round::F16,
                    dst: DType::Q4_0,
                }),
            ),
            tag(
                Phase::Decode,
                OpRole::Attention,
                "Attention",
                6,
                Part::Whole,
                Some(Precision::Attention {
                    q: Round::F16,
                    k: KvRead::Stored,
                    v: KvRead::Stored,
                    s: Round::None,
                    p: Round::None,
                    acc: Acc::F32,
                    q_scaled: false,
                    kv_tile: None,
                }),
                None,
            ),
        ]);
        let e = Emulation::from_report(&r).unwrap();
        assert_eq!(
            e.linear(Phase::Prefill, 7, 0, 3, Part::Whole),
            Some(LinearEmu {
                act: ActEmu::Round(Round::F16),
                weight: Round::F16,
                min: MinSum::None,
            })
        );
        assert_eq!(
            e.linear(Phase::Decode, 7, 0, 3, Part::Whole).unwrap().act,
            ActEmu::Int8(PLAIN)
        );
        assert_eq!(
            e.linear(Phase::Decode, 7, 0, 5, Part::ExpertsDown)
                .unwrap()
                .act,
            ActEmu::Int8(PLAIN)
        );
        assert_eq!(e.linear(Phase::Decode, 7, 0, 5, Part::Router), None);
        assert_eq!(e.linear(Phase::Decode, 8, 0, 3, Part::Whole), None);
        assert_eq!(e.kv_source(Phase::Decode, 7, 0, 4), Round::F16);
        assert_eq!(e.kv_source(Phase::Prefill, 7, 0, 4), Round::None);
        assert_eq!(
            e.attention(Phase::Decode, 7, 0, 6),
            Some(AttnEmu {
                q: Round::F16,
                ..AttnEmu::F32
            })
        );
        assert_eq!(e.attention(Phase::Prefill, 7, 0, 6), None);
    }

    #[test]
    fn a_run_the_table_cannot_reproduce_is_refused() {
        let f32l = linear(Act::F32, Weight::Widened);
        let f16 = linear(Act::F16, Weight::Widened);
        // Two precisions for one op in one run.
        let r = report(&[
            tag(
                Phase::Prefill,
                OpRole::Linear,
                "Linear",
                1,
                Part::Whole,
                Some(f32l),
                None,
            ),
            tag(
                Phase::Prefill,
                OpRole::Linear,
                "Linear",
                1,
                Part::Whole,
                Some(f16),
                None,
            ),
        ]);
        assert!(matches!(
            Emulation::from_report(&r),
            Err(Refusal::Conflicted(c)) if c == [(Phase::Prefill, 7, 1, Part::Whole)]
        ));
        // An inconsistent dispatch.
        let bad = Inconsistent {
            phase: Phase::Decode,
            op: "Linear",
            graph: 7,
            index: 1,
            kernel: "k",
            declared: f32l,
            read: None,
            weight: None,
        };
        let r = PrecisionReport::from_tags(&[], &[], &[bad]);
        assert_eq!(
            Emulation::from_report(&r).unwrap_err(),
            Refusal::Inconsistent(1)
        );
        // An untagged kernel.
        let u = Untagged {
            phase: Phase::Decode,
            role: OpRole::Linear,
            op: "Linear",
            kernel: Some("k"),
        };
        let r = PrecisionReport::from_tags(&[], &[u], &[]);
        assert!(matches!(
            Emulation::from_report(&r),
            Err(Refusal::Untagged(_))
        ));
        // Precisions this emulation does not reproduce.
        for (op, part, p) in [
            ("Linear", Part::Whole, linear(Act::Fp8, Weight::Fp8)),
            ("Linear", Part::Whole, linear(Act::F32, Weight::Fp8)),
            (
                "Linear",
                Part::Whole,
                linear(
                    Act::Int8 {
                        quant: Int8Quant {
                            block: Int8Block::Row,
                            variant: Int8Variant::Outlier,
                            ..PLAIN
                        },
                        fused: false,
                    },
                    Weight::Widened,
                ),
            ),
            (
                "MoeFfn",
                Part::ExpertsGateUp,
                linear(Act::F32, Weight::F16 { exact: false }),
            ),
        ] {
            let r = report(&[tag(
                Phase::Decode,
                OpRole::Linear,
                op,
                2,
                part,
                Some(p),
                None,
            )]);
            assert!(
                matches!(
                    Emulation::from_report(&r),
                    Err(Refusal::Unsupported { index: 2, .. })
                ),
                "{op} {p:?}"
            );
        }
    }

    #[test]
    fn an_int8_activation_decodes_as_its_consumers_read_it() {
        let mut x = vec![0f32; 32];
        x[..4].copy_from_slice(&[127.0, 2.5, -3.0, 1000.0 / 8.0]);
        let e = emulate::quantize(PLAIN, &x).unwrap();
        let back = decode_int8(PLAIN, &x).unwrap();
        for i in 0..32 {
            assert_eq!(back[i], f32::from(e.codes[i]) * e.dact[0]);
        }
        // A split outlier block carries its outlier whole: code times scale plus the remainder.
        let outlier = Int8Quant {
            variant: Int8Variant::Outlier,
            ..PLAIN
        };
        let mut x = vec![0.5f32; 32];
        x[3] = 1000.0;
        let back = decode_int8(outlier, &x).unwrap();
        let e = emulate::quantize(outlier, &x).unwrap();
        let (rem, lane) = e.hres[0].unwrap();
        assert_eq!(lane, 3);
        assert_eq!(back[3], f32::from(e.codes[3]) * e.dact[0].abs() + rem);
        assert!((back[3] - 1000.0).abs() <= 1000.0 * f32::EPSILON);
        // Two codes: within half a second step of the element.
        let two = Int8Quant {
            variant: Int8Variant::TwoCode,
            ..PLAIN
        };
        let x: Vec<f32> = (0..32).map(|i| (i as f32 * 0.37).sin()).collect();
        let back = decode_int8(two, &x).unwrap();
        let d = emulate::quantize(two, &x).unwrap().dact[0];
        for (b, v) in back.iter().zip(&x) {
            assert!(
                (b - v).abs() <= d / (2.0 * LO_DIV) * 1.001,
                "{b} against {v}"
            );
        }
    }

    #[test]
    fn a_uniform_table_answers_every_op_by_part() {
        let f16 = LinearEmu {
            act: ActEmu::Round(Round::F16),
            weight: Round::None,
            min: MinSum::None,
        };
        let e = Emulation::uniform_by_part(
            |p| {
                if p == Part::ExpertsDown {
                    f16
                } else {
                    LinearEmu::F32
                }
            },
            Round::Bf16,
        );
        for phase in [Phase::Prefill, Phase::Decode] {
            for part in PARTS {
                let want = if part == Part::ExpertsDown {
                    f16
                } else {
                    LinearEmu::F32
                };
                assert_eq!(
                    e.linear(phase, 3, 0, 9, part),
                    Some(want),
                    "{phase:?} {part:?}"
                );
            }
            assert_eq!(e.kv_source(phase, 3, 0, 9), Round::Bf16);
            assert_eq!(e.attention(phase, 3, 0, 9), Some(AttnEmu::F32));
        }
    }

    /// The weight formats of [`run_moe`]'s router and expert banks: the gate bank (gate and up
    /// fused when `up` is `None`), a split up bank, and the down bank.
    #[derive(Clone, Copy)]
    struct Banks {
        router: DType,
        gate: DType,
        up: Option<DType>,
        down: DType,
    }

    /// f32 banks, gate and up fused.
    const F32_FUSED: Banks = Banks {
        router: DType::F32,
        gate: DType::F32,
        up: None,
        down: DType::F32,
    };

    /// An f32 gate bank beside a Q8_0 up bank.
    const Q8_UP: Banks = Banks {
        router: DType::F32,
        gate: DType::F32,
        up: Some(DType::Q8_0),
        down: DType::F32,
    };

    /// One `Op::MoeFfn` run on an emulated reference of `emulation` (`None`: built from a report
    /// filing, for that op, each part in `parts` at f32), returning its output, its weights in
    /// the formats `banks` says.
    fn run_moe(
        emulation: Option<Emulation>,
        parts: &[Part],
        banks: Banks,
    ) -> infr_core::error::Result<Vec<f32>> {
        use infr_core::backend::{Backend, Bindings, BufferUsage};
        use infr_core::graph::{Activation, MoeGating, Op};
        use infr_core::tensor::TensorDesc;
        // 256 wide: a whole K-quant block per row.
        let (ne, n_expert, n_used, nff) = (256usize, 4usize, 2usize, 256usize);
        let split = banks.up.is_some();
        let mut g = Graph::new();
        let xi = g.input(TensorDesc::new(vec![1, ne], DType::F32));
        let ri = g.weight(TensorDesc::new(vec![n_expert, ne], banks.router));
        let gate_rows = if split { nff } else { 2 * nff };
        let gui = g.weight(TensorDesc::new(vec![n_expert, gate_rows, ne], banks.gate));
        let up_dt = banks.up.unwrap_or(DType::F32);
        let ui = g.weight(TensorDesc::new(vec![n_expert, nff, ne], up_dt));
        let di = g.weight(TensorDesc::new(vec![n_expert, ne, nff], banks.down));
        let yi = g.output(TensorDesc::new(vec![1, ne], DType::F32));
        g.push(Op::MoeFfn {
            x: xi,
            router_x: xi,
            router: ri,
            gate_exps: gui,
            up_exps: if split { ui } else { gui },
            down_exps: di,
            down_scale: None,
            fused_gate_up: !split,
            dst: yi,
            ne: ne as u32,
            n_expert: n_expert as u32,
            n_used: n_used as u32,
            n_ff_exp: nff as u32,
            scale: 1.0,
            act: Activation::Silu,
            gating: MoeGating::Softmax,
            norm_w: true,
            weight_before: false,
            ep_band: None,
            exp_probs_b: None,
            n_expert_groups: 1,
            n_expert_groups_used: 1,
            swiglu_clamp: None,
            expert_ids: None,
        });
        let emulation = emulation.unwrap_or_else(|| {
            let f32l = Precision::Linear {
                act: Act::F32,
                weight: Weight::Widened,
                acc: infr_core::precision::Acc::F32,
            };
            let tags: Vec<DispatchTag> = parts
                .iter()
                .map(|&part| DispatchTag {
                    graph: graph_id(&g),
                    index: 0,
                    ..tag(
                        Phase::Prefill,
                        OpRole::Linear,
                        "MoeFfn",
                        0,
                        part,
                        Some(f32l),
                        None,
                    )
                })
                .collect();
            Emulation::from_report(&report(&tags)).unwrap()
        });
        let be = crate::CpuBackend::reference_emulating(
            std::sync::Arc::new(infr_core::config::Config::default()),
            std::sync::Arc::new(emulation),
            false,
            false,
        );
        // `v` stored as `dt`.
        let upload = |dt: DType, v: Vec<f32>, usage| {
            let bytes = match dt {
                DType::F32 => bytemuck::cast_slice(&v).to_vec(),
                DType::Q8_0 => {
                    let mut q = vec![0u8; infr_gguf::nbytes(dt, v.len())];
                    crate::kvquant::quantize_q8_0_row(&v, &mut q);
                    q
                }
                DType::Q4_0 | DType::Q4_1 | DType::Q5_0 | DType::Q5_1 => {
                    let mut q = vec![0u8; infr_gguf::nbytes(dt, v.len())];
                    crate::kvquant::quantize_row(dt, &v, &mut q);
                    q
                }
                // The K-quants have no host quantizer here: a valid weight of the same size.
                _ => infr_testkit::synth_weight(dt, v.len(), 0x5eed),
            };
            let b = be.alloc(bytes.len(), usage).unwrap();
            be.upload(b.as_ref(), &bytes).unwrap();
            b
        };
        let sin = |n: usize, step: f32| (0..n).map(|i| (i as f32 * step).sin()).collect();
        let xb = upload(DType::F32, sin(ne, 0.11), BufferUsage::Activations);
        let rb = upload(banks.router, sin(n_expert * ne, 0.37), BufferUsage::Weights);
        let gub = upload(
            banks.gate,
            sin(n_expert * gate_rows * ne, 0.017),
            BufferUsage::Weights,
        );
        let db = upload(
            banks.down,
            sin(n_expert * ne * nff, 0.029),
            BufferUsage::Weights,
        );
        let up: Vec<f32> = (0..n_expert * nff * ne)
            .map(|i| (i as f32 * 0.023).cos())
            .collect();
        let ub = upload(up_dt, up, BufferUsage::Weights);
        let yb = be.alloc(ne * 4, BufferUsage::Activations).unwrap();
        let mut bind = Bindings::new();
        bind.bind(xi, xb.as_ref());
        bind.bind(ri, rb.as_ref());
        bind.bind(gui, gub.as_ref());
        bind.bind(ui, ub.as_ref());
        bind.bind(di, db.as_ref());
        bind.bind(yi, yb.as_ref());
        let plan = be.compile(&g).unwrap();
        be.execute(plan.as_ref(), &bind)?;
        let mut out = vec![0u8; ne * 4];
        be.download(yb.as_ref(), &mut out).unwrap();
        Ok(out
            .as_chunks::<4>()
            .0
            .iter()
            .map(|&b| f32::from_le_bytes(b))
            .collect())
    }

    /// A report of two forwards of one graph in which op 3 ran an int8 kernel and then an f32
    /// one, and op 4 ran alike in both.
    fn two_forwards(first: Precision, second: Precision) -> PrecisionReport {
        two_forwards_of(first, second, None)
    }

    /// [`two_forwards`] with the GPU run's count of the graph's forwards, `counted`.
    fn two_forwards_of(
        first: Precision,
        second: Precision,
        counted: Option<GraphForwards>,
    ) -> PrecisionReport {
        let op3 = |p| {
            tag(
                Phase::Prefill,
                OpRole::Linear,
                "Linear",
                3,
                Part::Whole,
                Some(p),
                None,
            )
        };
        let f32l = linear(Act::F32, Weight::Widened);
        let op4 = tag(
            Phase::Prefill,
            OpRole::Linear,
            "Linear",
            4,
            Part::Whole,
            Some(f32l),
            None,
        );
        let (a, b) = (op3(first), op3(second));
        PrecisionReport::from_forward_tags(
            [(0, &a), (0, &op4), (1, &b), (1, &op4)],
            counted.map(|f| (Phase::Prefill, 7, f)),
            &[],
            &[],
        )
    }

    fn int8_linear() -> Precision {
        linear(
            Act::Int8 {
                quant: PLAIN,
                fused: false,
            },
            Weight::Int8Codes { min: MinSum::None },
        )
    }

    /// The short last chunk of a prefill runs other kernels than the chunks before it, in the
    /// same graph: each forward's op is emulated with its own precision, and an op every forward
    /// ran alike answers every forward. A forward that filed nothing has no entry, unless the GPU
    /// run says it replayed a recording: then it takes the last forward before it that filed.
    #[test]
    fn an_op_whose_forwards_ran_two_precisions_is_emulated_forward_by_forward() {
        let f32l = linear(Act::F32, Weight::Widened);
        let e = Emulation::from_report(&two_forwards(int8_linear(), f32l))
            .unwrap_or_else(|r| panic!("{r}"));
        let act = |e: &Emulation, forward, index| {
            e.linear(Phase::Prefill, 7, forward, index, Part::Whole)
                .map(|l| l.act)
        };
        assert_eq!(act(&e, 0, 3), Some(ActEmu::Int8(PLAIN)));
        assert_eq!(act(&e, 1, 3), Some(ActEmu::None));
        assert_eq!(act(&e, 2, 3), None, "a forward that filed nothing");
        for forward in 0..3 {
            assert_eq!(act(&e, forward, 4), Some(ActEmu::None));
        }
        let replayed = Emulation::from_report(&two_forwards_of(
            int8_linear(),
            f32l,
            Some(GraphForwards {
                run: 4,
                replayed: vec![2],
            }),
        ))
        .unwrap_or_else(|r| panic!("{r}"));
        assert_eq!(
            act(&replayed, 2, 3),
            Some(ActEmu::None),
            "replays forward 1"
        );
        assert_eq!(act(&replayed, 3, 3), None, "neither filed nor replayed");
        // An op first filed in forward 1 has no entry for forward 0.
        let later = tag(
            Phase::Prefill,
            OpRole::Linear,
            "Linear",
            5,
            Part::Whole,
            Some(f32l),
            None,
        );
        let i8_later = DispatchTag {
            prec: Some(int8_linear()),
            ..later
        };
        let r = PrecisionReport::from_forward_tags([(1, &later), (2, &i8_later)], [], &[], &[]);
        let e = Emulation::from_report(&r).unwrap_or_else(|r| panic!("{r}"));
        assert_eq!(e.linear(Phase::Prefill, 7, 0, 5, Part::Whole), None);
        assert_eq!(
            e.linear(Phase::Prefill, 7, 2, 5, Part::Whole)
                .map(|l| l.act),
            Some(ActEmu::Int8(PLAIN))
        );
    }

    /// A table holds the emulated run's forwards to the GPU run's count of each graph: a forward
    /// past it is an error as it runs, and a run that ends short of it is an error at the end. A
    /// table made without counts checks nothing.
    #[test]
    fn the_emulated_run_must_execute_the_forwards_the_gpu_run_counted() {
        let f32l = linear(Act::F32, Weight::Widened);
        let counted = Emulation::from_report(&two_forwards_of(
            int8_linear(),
            f32l,
            Some(GraphForwards {
                run: 2,
                replayed: vec![],
            }),
        ))
        .unwrap_or_else(|r| panic!("{r}"));
        assert_eq!(counted.check_forward(Phase::Prefill, 7, 1), Ok(()));
        assert!(counted.check_forward(Phase::Prefill, 7, 2).is_err());
        assert_eq!(counted.check_forward(Phase::Decode, 7, 9), Ok(()));
        assert_eq!(counted.check_forward(Phase::Prefill, 8, 9), Ok(()));
        let ran = |n| HashMap::from([((Phase::Prefill, 7), n)]);
        assert_eq!(counted.check_forwards_run(&ran(2)), Ok(()));
        let short = counted.check_forwards_run(&ran(1)).unwrap_err();
        assert!(short.contains("GPU 2, emulated 1"), "{short}");
        assert!(counted.check_forwards_run(&HashMap::new()).is_err());
        let uncounted = Emulation::from_report(&two_forwards(int8_linear(), f32l)).unwrap();
        assert_eq!(uncounted.check_forward(Phase::Prefill, 7, 9), Ok(()));
        assert_eq!(uncounted.check_forwards_run(&HashMap::new()), Ok(()));
    }

    /// Two precisions for one op within one forward stay a conflict however the run's forwards
    /// are numbered.
    #[test]
    fn two_precisions_in_one_forward_are_still_refused() {
        let f32l = linear(Act::F32, Weight::Widened);
        let op3 = |p| {
            tag(
                Phase::Prefill,
                OpRole::Linear,
                "Linear",
                3,
                Part::Whole,
                Some(p),
                None,
            )
        };
        let (a, b) = (op3(int8_linear()), op3(f32l));
        let r = PrecisionReport::from_forward_tags([(0, &a), (1, &a), (1, &b)], [], &[], &[]);
        assert!(
            matches!(
                Emulation::from_report(&r),
                Err(Refusal::Conflicted(c)) if c == [(Phase::Prefill, 7, 3, Part::Whole)]
            ),
            "{r}"
        );
    }

    /// A table that rounds an op one way in one forward and another way in the next keys the
    /// cache apart from a table that rounds it either way in every forward, and from the same
    /// two forwards swapped.
    #[test]
    fn a_table_filed_by_forward_has_its_own_fingerprint() {
        let f32l = linear(Act::F32, Weight::Widened);
        let fp = |r: &PrecisionReport| {
            Emulation::from_report(r)
                .unwrap_or_else(|r| panic!("{r}"))
                .fingerprint()
        };
        let by_forward = fp(&two_forwards(int8_linear(), f32l));
        let swapped = fp(&two_forwards(f32l, int8_linear()));
        let all_f32 = fp(&two_forwards(f32l, f32l));
        let all_int8 = fp(&two_forwards(int8_linear(), int8_linear()));
        assert!(by_forward.contains("forward 1"), "{by_forward}");
        assert!(!all_f32.contains("forward"), "{all_f32}");
        let counted = |run| {
            fp(&two_forwards_of(
                int8_linear(),
                f32l,
                Some(GraphForwards {
                    run,
                    replayed: vec![2],
                }),
            ))
        };
        assert_ne!(counted(3), by_forward, "the counts are part of the key");
        assert_ne!(counted(3), counted(4));
        let all = [&by_forward, &swapped, &all_f32, &all_int8];
        for (i, a) in all.iter().enumerate() {
            for b in &all[i + 1..] {
                assert_ne!(a, b);
            }
        }
        assert_eq!(by_forward, fp(&two_forwards(int8_linear(), f32l)));
    }

    /// What [`run_linear`] returns: each forward's output or the first execute's error, and the
    /// backend's check of the forwards it ran.
    type LinearRun = (Result<Vec<Vec<f32>>, String>, Result<(), String>);

    /// One `Op::Linear` (op 0) executed `times` times on an emulated reference of `emulation`:
    /// each forward's output, or the first execute's error, and the backend's check of the
    /// forwards it ran ([`crate::CpuBackend::emulated_forwards_check`]).
    fn run_linear(emulation: impl FnOnce(u64) -> Emulation, times: usize) -> LinearRun {
        use infr_core::backend::{Backend, Bindings, BufferUsage};
        use infr_core::graph::Op;
        use infr_core::tensor::TensorDesc;
        let (in_f, out_f) = (64usize, 8usize);
        let mut g = Graph::new();
        let xi = g.input(TensorDesc::new(vec![1, in_f], DType::F32));
        let wi = g.weight(TensorDesc::new(vec![out_f, in_f], DType::F32));
        let yi = g.output(TensorDesc::new(vec![1, out_f], DType::F32));
        g.push(Op::Linear {
            x: xi,
            weight: wi,
            dst: yi,
            m: 1,
            in_f: in_f as u32,
            out_f: out_f as u32,
            w_off: 0,
        });
        let be = crate::CpuBackend::reference_emulating(
            std::sync::Arc::new(infr_core::config::Config::default()),
            std::sync::Arc::new(emulation(graph_id(&g))),
            false,
            false,
        );
        let upload = |v: Vec<f32>, usage| {
            let b = be.alloc(v.len() * 4, usage).unwrap();
            be.upload(b.as_ref(), bytemuck::cast_slice(&v)).unwrap();
            b
        };
        // Values no f16 holds, so rounding the activations to f16 moves the output.
        let xb = upload(
            (0..in_f).map(|i| (i as f32 * 0.37).sin() / 3.0).collect(),
            BufferUsage::Activations,
        );
        let wb = upload(
            (0..out_f * in_f).map(|i| (i as f32 * 0.11).cos()).collect(),
            BufferUsage::Weights,
        );
        let yb = be.alloc(out_f * 4, BufferUsage::Activations).unwrap();
        let mut bind = Bindings::new();
        bind.bind(xi, xb.as_ref());
        bind.bind(wi, wb.as_ref());
        bind.bind(yi, yb.as_ref());
        let plan = be.compile(&g).unwrap();
        be.op_phase(Phase::Prefill);
        let run = || -> Result<Vec<f32>, String> {
            be.execute(plan.as_ref(), &bind)
                .map_err(|e| e.to_string())?;
            let mut out = vec![0u8; out_f * 4];
            be.download(yb.as_ref(), &mut out).unwrap();
            Ok(bytemuck::cast_slice::<u8, f32>(&out).to_vec())
        };
        let outs = (0..times).map(|_| run()).collect();
        (outs, be.emulated_forwards_check())
    }

    /// [`run_linear`] twice, each execute and the check expected to pass.
    fn run_linear_twice(emulation: impl FnOnce(u64) -> Emulation) -> Vec<Vec<f32>> {
        let (outs, check) = run_linear(emulation, 2);
        check.unwrap_or_else(|e| panic!("{e}"));
        outs.unwrap_or_else(|e| panic!("{e}"))
    }

    /// The emulated reference counts the forwards of each graph it executes, as the GPU's
    /// precision log does, and rounds each as the table filed that forward.
    #[test]
    fn each_forward_of_a_graph_runs_with_the_precision_its_gpu_forward_declared() {
        let f16 = linear(Act::F16, Weight::Widened);
        let f32l = linear(Act::F32, Weight::Widened);
        let table = |first, second| {
            move |graph: u64| {
                let t = |p| DispatchTag {
                    graph,
                    index: 0,
                    ..tag(
                        Phase::Prefill,
                        OpRole::Linear,
                        "Linear",
                        0,
                        Part::Whole,
                        Some(p),
                        None,
                    )
                };
                let (a, b) = (t(first), t(second));
                let counted = GraphForwards {
                    run: 2,
                    replayed: vec![],
                };
                Emulation::from_report(&PrecisionReport::from_forward_tags(
                    [(0, &a), (1, &b)],
                    [(Phase::Prefill, graph, counted)],
                    &[],
                    &[],
                ))
                .unwrap_or_else(|r| panic!("{r}"))
            }
        };
        let f16_out = run_linear_twice(table(f16, f16)).remove(0);
        let f32_out = run_linear_twice(table(f32l, f32l)).remove(0);
        assert_ne!(f16_out, f32_out, "rounding to f16 moved nothing");
        assert_eq!(
            run_linear_twice(table(f16, f32l)),
            [f16_out.clone(), f32_out.clone()]
        );
        assert_eq!(run_linear_twice(table(f32l, f16)), [f32_out, f16_out]);
        // A third forward the GPU run never ran fails as it runs; a run that stops after one
        // forward fails the check at its end.
        let (outs, _) = run_linear(table(f16, f32l), 3);
        let past = outs.unwrap_err();
        assert!(past.contains("which the GPU run ran 2 times"), "{past}");
        let (outs, check) = run_linear(table(f16, f32l), 1);
        assert!(outs.is_ok());
        assert!(check.unwrap_err().contains("GPU 2, emulated 1"));
    }

    /// A split gate/up's up GEMM takes the activation its own weight format is fed: a candidate
    /// quantizer reaches a Q8_0 up bank behind an f32 gate bank, which it leaves alone.
    #[test]
    fn a_split_up_gemm_is_emulated_for_its_own_format() {
        let sim = ActSim {
            block: 32,
            keep: 0,
            ratio: 0,
            qmax: 7,
            split: false,
            sub: 0,
            emax: 0,
        };
        let candidate = Emulation::uniform(
            LinearEmu {
                act: ActEmu::Candidate {
                    q8: sim,
                    q8_32: sim,
                },
                weight: Round::None,
                min: MinSum::None,
            },
            Round::None,
        );
        let f32s = || Some(Emulation::uniform(LinearEmu::F32, Round::None));
        let plain = run_moe(f32s(), &[], Q8_UP).unwrap();
        let emulated = run_moe(Some(candidate), &[], Q8_UP).unwrap();
        assert_ne!(
            plain, emulated,
            "the Q8_0 up bank's activations were not simulated"
        );
        // Fused over f32 banks, the candidate leaves every GEMM alone.
        let fused = run_moe(f32s(), &[], F32_FUSED).unwrap();
        let candidate_fused = Emulation::uniform(
            LinearEmu {
                act: ActEmu::Candidate {
                    q8: sim,
                    q8_32: sim,
                },
                weight: Round::None,
                min: MinSum::None,
            },
            Round::None,
        );
        assert_eq!(
            run_moe(Some(candidate_fused), &[], F32_FUSED).unwrap(),
            fused
        );
    }

    #[test]
    fn a_part_of_an_op_the_report_did_not_file_is_refused() {
        let all = [Part::Router, Part::ExpertsGateUp, Part::ExpertsDown];
        run_moe(None, &all, F32_FUSED).expect("every part filed");
        for missing in all {
            let parts: Vec<Part> = all.into_iter().filter(|&p| p != missing).collect();
            let err = run_moe(None, &parts, F32_FUSED)
                .expect_err("a part missing")
                .to_string();
            assert!(err.contains(&format!("filed no {missing:?}")), "{err}");
        }
    }

    /// The sum order is part of a table's identity, but the default order adds nothing to its
    /// fingerprint: the table's own key is what it was before the order existed.
    #[test]
    fn the_reversed_sum_order_has_its_own_fingerprint_and_forward_keeps_the_old_one() {
        let plain = Emulation::uniform(LinearEmu::F32, Round::None);
        assert_eq!(
            plain.fingerprint(),
            "uniform ExpertsDown LinearEmu { act: None, weight: None, min: None }\n\
             uniform ExpertsGateUp LinearEmu { act: None, weight: None, min: None }\n\
             uniform Router LinearEmu { act: None, weight: None, min: None }\n\
             uniform Whole LinearEmu { act: None, weight: None, min: None }\n\
             uniform kv None",
            "the pre-order fingerprint of an all-f32 uniform table"
        );
        assert_eq!(
            plain
                .clone()
                .with_sum_order(SumOrder::Forward)
                .fingerprint(),
            plain.fingerprint()
        );
        assert_eq!(Emulation::default().fingerprint(), "");
        let reversed = plain.clone().with_sum_order(SumOrder::Reversed);
        assert_ne!(reversed.fingerprint(), plain.fingerprint());
        assert_eq!(reversed.sum_order(), SumOrder::Reversed);
        assert_eq!(plain.sum_order(), SumOrder::Forward);
    }

    /// Every explicit order sums the same products: each is close to the f64 sum, and the orders
    /// differ from each other (a test that all were one order would pass the first check alone).
    #[test]
    fn the_explicit_sum_orders_all_sum_the_products_and_differ_from_each_other() {
        // 5000 terms of mixed magnitude (a fixed LCG, four decades) and sign, not a multiple of
        // 32, so every order meets a partial sub-block.
        let mut lcg = rngr::Lcg32::new(0x9E37_79B9);
        let mut next = || (lcg.next_u32() >> 8) as f32 / (1u32 << 24) as f32 * 2.0 - 1.0;
        let a: Vec<f32> = (0..5000).map(|i| next() * 10f32.powi(i % 4 - 1)).collect();
        let b: Vec<f32> = (0..5000).map(|_| next()).collect();
        let exact: f64 = a.iter().zip(&b).map(|(&x, &y)| x as f64 * y as f64).sum();
        let orders = [
            SumOrder::Pairwise,
            SumOrder::LaneTree64,
            SumOrder::Blocked32,
            SumOrder::Strided8,
        ];
        let sums: Vec<f32> = orders
            .iter()
            .map(|o| o.explicit_dot(&a, &b).expect("an explicit order"))
            .collect();
        for (o, &v) in orders.iter().zip(&sums) {
            assert!(
                ((v as f64 - exact) / exact).abs() < 1e-5,
                "{o:?}: {v} vs {exact}"
            );
        }
        for i in 0..sums.len() {
            for j in i + 1..sums.len() {
                assert_ne!(
                    sums[i].to_bits(),
                    sums[j].to_bits(),
                    "{:?} and {:?} summed in the same order",
                    orders[i],
                    orders[j]
                );
            }
        }
        assert!(SumOrder::Forward.explicit_dot(&a, &b).is_none());
        assert!(SumOrder::Reversed.explicit_dot(&a, &b).is_none());
    }

    /// Every order has its own fingerprint, and the default one keeps the fingerprint the table
    /// had before orders existed.
    #[test]
    fn every_sum_order_has_its_own_fingerprint_and_forward_adds_none() {
        let plain = Emulation::uniform(LinearEmu::F32, Round::None);
        let prints: Vec<String> = SumOrder::ALL
            .iter()
            .map(|&o| plain.clone().with_sum_order(o).fingerprint())
            .collect();
        let mut distinct = prints.clone();
        distinct.sort();
        distinct.dedup();
        assert_eq!(distinct.len(), SumOrder::ALL.len());
        assert_eq!(SumOrder::ALL[0], SumOrder::Forward);
        assert_eq!(prints[0], plain.fingerprint());
        assert!(!prints[0].contains("sum_order"));
        for p in &prints[1..] {
            assert!(p.contains("sum_order"), "{p}");
        }
    }

    /// `pairwise` against a plain recursive tree: on a power-of-two length they are one tree, on
    /// any other length the leftover blocks add smallest first, which these cases pin.
    #[test]
    fn the_iterative_pairwise_sum_is_the_documented_tree() {
        fn tree(p: &[f32]) -> f32 {
            match p.len() {
                0 => 0.0,
                1 => p[0],
                n => tree(&p[..n / 2]) + tree(&p[n / 2..]),
            }
        }
        let mut lcg = rngr::Lcg32::new(7);
        let mut next = || (lcg.next_u32() >> 8) as f32 / (1u32 << 24) as f32 - 0.5;
        let ones = |n: usize| vec![1f32; n];
        for n in [0usize, 1, 2, 4, 64, 1024] {
            let a: Vec<f32> = (0..n).map(|_| next() * 1000.0).collect();
            let want = tree(&a);
            let got = SumOrder::Pairwise.explicit_dot(&a, &ones(n)).unwrap();
            assert_eq!(got.to_bits(), want.to_bits(), "n = {n}");
        }
        // [big, 1, 1]: the block {big, 1} is big (the 1 is absorbed), then + the lone 1 is big
        // again; the other grouping, big + (1 + 1), would be big + 2.
        let big = 16_777_216f32;
        assert_eq!(
            SumOrder::Pairwise.explicit_dot(&[big, 1.0, 1.0], &ones(3)),
            Some(big)
        );
        // [1, big, 1, 1, 1]: the block of four is (1 + big) + (1 + 1) = big + 2, then the lone 1
        // makes a tie between big + 2 and big + 4 that rounds to the even one.
        assert_eq!(
            SumOrder::Pairwise.explicit_dot(&[1.0, big, 1.0, 1.0, 1.0], &ones(5)),
            Some(big + 4.0)
        );
    }

    /// Small hand-computed cases pin each order's shape: with the magnitudes chosen so f32
    /// absorbs the small terms, only the right grouping returns the right value.
    #[test]
    fn each_explicit_order_groups_its_terms_as_documented() {
        let big = 16_777_216f32; // 2^24: adding 1.0 to it is absorbed in f32
        let ones = |n: usize| vec![1f32; n];
        // Pairwise of [big, 1, 1, 1]: (big + 1) + (1 + 1) = big + 2 (the pair's 2 survives);
        // sequential gives big.
        let a = [big, 1.0, 1.0, 1.0];
        assert_eq!(
            SumOrder::Pairwise.explicit_dot(&a, &ones(4)),
            Some(big + 2.0)
        );
        // Strided8 over [1 x 7, big, 1 x 8]: every lane holds two ones except lane 7, whose
        // second one is absorbed into big; the left-to-right lane sum is 14 + big. A sequential
        // sum reaches big after 7 and ends elsewhere.
        let mut a = vec![1f32; 7];
        a.push(big);
        a.extend(ones(8));
        assert_eq!(
            SumOrder::Strided8.explicit_dot(&a, &ones(16)),
            Some(big + 14.0)
        );
        // Blocked32 of [big, 1 x 63]: block 0 = big (31 ones absorbed), block 1 = 32.
        let mut a = vec![big];
        a.extend(ones(63));
        assert_eq!(
            SumOrder::Blocked32.explicit_dot(&a, &ones(64)),
            Some(big + 32.0)
        );
        // LaneTree64 of 64 sub-blocks of ones: each lane holds 32, the tree makes 64 * 32.
        assert_eq!(
            SumOrder::LaneTree64.explicit_dot(&ones(64 * 32), &ones(64 * 32)),
            Some(2048.0)
        );
    }

    /// Every field a table's fingerprint must tell apart: each case changes one thing about the
    /// report the table is made from, and the fingerprint must change with it; the accumulator
    /// is the one thing a Linear declares that the table does not hold, so it must not.
    #[test]
    fn two_tables_have_two_fingerprints_and_one_table_has_one() {
        let f16 = linear(Act::F16, Weight::F16 { exact: false });
        let attn = |q: Round| Precision::Attention {
            q,
            k: KvRead::Stored,
            v: KvRead::Stored,
            s: Round::None,
            p: Round::None,
            acc: Acc::F32,
            q_scaled: false,
            kv_tile: None,
        };
        /// One op of each role: a Linear, a KV store (`src` rounded), an attention (`q` rounded)
        /// and, when `known_only` names an index, a KV store that rounds nothing, which the table
        /// only knows.
        struct Spec {
            linear: Precision,
            phase: Phase,
            graph: u64,
            index: u32,
            part: Part,
            src: Round,
            q: Round,
            known_only: Option<u32>,
        }
        let base = || Spec {
            linear: f16,
            phase: Phase::Decode,
            graph: 7,
            index: 3,
            part: Part::Whole,
            src: Round::F16,
            q: Round::F16,
            known_only: None,
        };
        let table = |sp: Spec| {
            let at = |t: DispatchTag| DispatchTag {
                graph: sp.graph,
                ..t
            };
            let mut tags = vec![
                at(tag(
                    sp.phase,
                    OpRole::Linear,
                    "Linear",
                    sp.index,
                    sp.part,
                    Some(sp.linear),
                    None,
                )),
                at(tag(
                    sp.phase,
                    OpRole::KvWrite,
                    "WriteKv",
                    9,
                    Part::Whole,
                    None,
                    Some(Rounds::Kv {
                        src: sp.src,
                        dst: DType::Q4_0,
                    }),
                )),
                at(tag(
                    sp.phase,
                    OpRole::Attention,
                    "Attention",
                    10,
                    Part::Whole,
                    Some(attn(sp.q)),
                    None,
                )),
            ];
            if let Some(index) = sp.known_only {
                tags.push(at(tag(
                    sp.phase,
                    OpRole::KvWrite,
                    "WriteKv",
                    index,
                    Part::Whole,
                    None,
                    None,
                )));
            }
            Emulation::from_report(&report(&tags)).unwrap()
        };
        let reference = table(base()).fingerprint();
        assert_eq!(
            reference,
            table(base()).fingerprint(),
            "one table, one fingerprint"
        );
        let other = |what: &str, e: Emulation| {
            assert_ne!(reference, e.fingerprint(), "{what}");
        };
        other(
            "an activation type",
            table(Spec {
                linear: linear(Act::Bf16, Weight::F16 { exact: false }),
                ..base()
            }),
        );
        other(
            "a weight rounding",
            table(Spec {
                linear: linear(Act::F16, Weight::Widened),
                ..base()
            }),
        );
        other("an op index", table(Spec { index: 4, ..base() }));
        other(
            "a part",
            table(Spec {
                part: Part::Router,
                ..base()
            }),
        );
        other(
            "a phase",
            table(Spec {
                phase: Phase::Prefill,
                ..base()
            }),
        );
        other("a graph id", table(Spec { graph: 8, ..base() }));
        other(
            "a KV source rounding",
            table(Spec {
                src: Round::Bf16,
                ..base()
            }),
        );
        other(
            "an attention op's declaration",
            table(Spec {
                q: Round::None,
                ..base()
            }),
        );
        other(
            "an op the table only knows",
            table(Spec {
                known_only: Some(11),
                ..base()
            }),
        );
        assert_eq!(
            reference,
            table(Spec {
                linear: Precision::Linear {
                    act: Act::F16,
                    weight: Weight::F16 { exact: false },
                    acc: Acc::I32,
                },
                ..base()
            })
            .fingerprint(),
            "the accumulator is not a rounding the table applies"
        );

        let uniform = |f: fn(Part) -> LinearEmu| Emulation::uniform_by_part(f, Round::None);
        let f16_act = LinearEmu {
            act: ActEmu::Round(Round::F16),
            ..LinearEmu::F32
        };
        let plain = uniform(|_| LinearEmu::F32);
        other("a uniform table", plain.clone());
        assert_eq!(
            plain.fingerprint(),
            uniform(|_| LinearEmu::F32).fingerprint()
        );
        for part in PARTS {
            let moved = Emulation::uniform_by_part(
                |p| {
                    if p == part {
                        f16_act
                    } else {
                        LinearEmu::F32
                    }
                },
                Round::None,
            );
            assert_ne!(plain.fingerprint(), moved.fingerprint(), "uniform {part:?}");
        }
        assert_ne!(
            plain.fingerprint(),
            Emulation::uniform(LinearEmu::F32, Round::Bf16).fingerprint(),
            "a uniform KV source"
        );
        assert_ne!(
            plain.fingerprint(),
            plain.clone().with_attention(AttnEmu::F32).fingerprint(),
            "a uniform attention"
        );
    }

    #[test]
    fn a_weight_rounding_the_expert_decode_skips_is_refused() {
        for part in [Part::Router, Part::ExpertsGateUp, Part::ExpertsDown] {
            let e = Emulation::uniform_by_part(
                |p| LinearEmu {
                    act: ActEmu::None,
                    weight: if p == part { Round::Bf16 } else { Round::None },
                    min: MinSum::None,
                },
                Round::None,
            );
            let err = run_moe(Some(e), &[], F32_FUSED)
                .expect_err("a weight rounding")
                .to_string();
            assert!(
                err.contains("does not emulate a weight rounding"),
                "{part:?}: {err}"
            );
        }
        run_moe(
            Some(Emulation::uniform(LinearEmu::F32, Round::None)),
            &[],
            F32_FUSED,
        )
        .expect("f32");
    }

    #[test]
    fn an_identity_emulation_is_recognised() {
        assert!(LinearEmu::F32.is_identity(DType::Q4K));
        let sim = ActSim {
            block: 256,
            keep: 0,
            ratio: 0,
            qmax: 127,
            split: false,
            sub: 0,
            emax: 0,
        };
        let cand = LinearEmu {
            act: ActEmu::Candidate {
                q8: sim,
                q8_32: sim,
            },
            weight: Round::None,
            min: MinSum::None,
        };
        assert!(
            cand.is_identity(DType::F16),
            "a candidate leaves float weights alone"
        );
        assert!(!cand.is_identity(DType::Q4K));
        let half = LinearEmu {
            act: ActEmu::None,
            weight: Round::F16,
            min: MinSum::None,
        };
        assert!(!half.is_identity(DType::F32));
    }

    /// `PLAIN` int8 activations whose min term is taken as `min`.
    fn int8_min(min: MinSum) -> LinearEmu {
        LinearEmu {
            act: ActEmu::Int8(PLAIN),
            weight: Round::None,
            min,
        }
    }

    /// `w`, one weight row of `in_f` elements in the min-carrying format `dt`, dotted against
    /// GPU int8 activations by the emulation, against the kernel's sum taken in f64 from the
    /// format's factored parts: per 16-element run `(d·sc)·Σ code·(dact·qa)`, plus each block's
    /// minimum times the stored block sum. Returns the emulation's error and how far the decoded
    /// sum alone would sit from the kernel's, both relative to the sum of the terms' magnitudes
    /// (what an f32 sum's rounding scales with).
    fn min_term_against_the_kernel(dt: DType, w: &[u8], in_f: usize) -> (f64, f64) {
        let x: Vec<f32> = (0..in_f).map(|i| (i as f32 * 0.731).sin() * 3.3).collect();
        let emu = int8_min(MinSum::Stored);
        let xd = emu.activations(dt, in_f, &x).unwrap().unwrap();
        let corr = emu.min_corrections(dt, in_f, &x).unwrap().unwrap();
        let wf = crate::bytes_to_f32(w, dt);
        let decoded: f32 = wf.iter().zip(&xd).map(|(a, b)| a * b).sum();
        let mut got = [decoded];
        add_min_term(dt, w, in_f, &corr, &mut got);
        let q = emulate::quantize(PLAIN, &x).unwrap();
        let (qpb, bpb) = infr_core::decode_spec::block_layout(dt);
        let (mut want, mut size) = (0f64, 0f64);
        for (b, blk) in w.chunks(bpb).enumerate() {
            let mut codes = vec![0u8; qpb];
            let mut scm = vec![0i16; qpb / 16 * 2];
            let [d, dmin] = infr_gguf::dequant::factor_block(dt, blk, &mut codes, &mut scm);
            for (run, sm) in scm.chunks(2).enumerate() {
                let scale = f64::from(d.to_f32() * f32::from(sm[0]));
                for e in run * 16..run * 16 + 16 {
                    let i = b * qpb + e;
                    let a = f64::from(q.dact[i / 32]) * f64::from(q.codes[i]);
                    let t = scale * f64::from(codes[e]) * a;
                    want += t;
                    size += t.abs();
                }
                // A 32-element block's minimum, once: its second run carries the same.
                if run % 2 == 0 {
                    let min = f64::from(dmin.to_f32() * f32::from(sm[1]));
                    let t = min * f64::from(q.sact[(b * qpb + run * 16) / 32]);
                    want += t;
                    size += t.abs();
                }
            }
        }
        (
            (f64::from(got[0]) - want).abs() / size,
            (f64::from(decoded) - want).abs() / size,
        )
    }

    /// A min-carrying weight row's dot against GPU int8 activations is the kernel's: the
    /// minimum times the stored block sum, not times the sum of the decoded activations. Q4_1 is
    /// built by hand, Q4_K and Q5_K synthesized.
    #[test]
    fn a_min_term_reads_the_stored_block_sum() {
        let (d, mins) = (0.5f32, [-3.0f32, -2.0]);
        let mut q4_1 = Vec::new();
        for m in mins {
            q4_1.extend_from_slice(&half::f16::from_f32(d).to_le_bytes());
            q4_1.extend_from_slice(&half::f16::from_f32(m).to_le_bytes());
            q4_1.extend((0..16u8).map(|j| j | ((15 - j) << 4)));
        }
        let cases = [
            (DType::Q4_1, q4_1, 64),
            (
                DType::Q4K,
                infr_testkit::synth_weight(DType::Q4K, 512, 7),
                512,
            ),
            (
                DType::Q5K,
                infr_testkit::synth_weight(DType::Q5K, 512, 7),
                512,
            ),
        ];
        for (dt, w, in_f) in cases {
            let (err, moved) = min_term_against_the_kernel(dt, &w, in_f);
            // An f32 sum of these terms rounds by a few ulp of their size.
            assert!(err <= 1e-6, "{dt:?}: {err:e} from the kernel's sum");
            assert!(
                moved > 10.0 * err.max(1e-9),
                "{dt:?}: the stored sum moved nothing ({moved:e} decoded, {err:e} emulated)"
            );
        }
    }

    #[test]
    fn a_stored_min_sum_changes_only_a_format_with_a_block_minimum() {
        let x = vec![0.5f32; 256];
        let stored = int8_min(MinSum::Stored);
        assert!(stored
            .min_corrections(DType::Q4_1, 256, &x)
            .unwrap()
            .is_some());
        // Q2_K's minimum changes every 16 elements and its kernels sum the codes, the decoded
        // sum; the other formats have none.
        for dt in [DType::Q2K, DType::Q3K, DType::Q6K, DType::Q8_0, DType::Q4_0] {
            assert_eq!(stored.min_corrections(dt, 256, &x), Ok(None), "{dt:?}");
        }
        assert_eq!(
            int8_min(MinSum::None).min_corrections(DType::Q4_1, 256, &x),
            Ok(None)
        );
        let row = LinearEmu {
            act: ActEmu::Int8(Int8Quant {
                block: Int8Block::Row,
                ..PLAIN
            }),
            ..stored
        };
        let err = row.min_corrections(DType::Q4_1, 256, &x).unwrap_err();
        assert!(err.contains("stores no block sum"), "{err}");
        assert!(!stored.is_identity(DType::F32));
    }

    /// Each part of a routed-expert FFN over Q4_1 weights takes its min term from the stored
    /// block sum: the router, the gate and up GEMMs and the down GEMMs.
    #[test]
    fn every_part_of_a_routed_expert_ffn_reads_the_stored_block_sum() {
        let q4_1 = Banks {
            router: DType::Q4_1,
            gate: DType::Q4_1,
            up: Some(DType::Q4_1),
            down: DType::Q4_1,
        };
        let decoded = run_moe(
            Some(Emulation::uniform(int8_min(MinSum::None), Round::None)),
            &[],
            q4_1,
        )
        .unwrap();
        let unmoved: Vec<Part> = [Part::Router, Part::ExpertsGateUp, Part::ExpertsDown]
            .into_iter()
            .filter(|&part| {
                let e = Emulation::uniform_by_part(
                    |p| {
                        int8_min(if p == part {
                            MinSum::Stored
                        } else {
                            MinSum::None
                        })
                    },
                    Round::None,
                );
                run_moe(Some(e), &[], q4_1).unwrap() == decoded
            })
            .collect();
        assert!(
            unmoved.is_empty(),
            "the stored block sum moved nothing in {unmoved:?}"
        );
    }

    /// A split gate/up pair of two formats is two GEMMs under one declaration (the part's): the
    /// stored sum reaches the gate GEMM of a format with a block minimum and leaves the other
    /// alone, rather than refusing it.
    #[test]
    fn a_split_gate_and_up_of_two_formats_run_under_one_declaration() {
        for (gate, up, moves) in [
            (DType::Q4K, DType::Q6K, true),
            (DType::Q4_1, DType::Q8_0, true),
            (DType::Q2K, DType::Q3K, false),
        ] {
            let banks = Banks {
                router: DType::F32,
                gate,
                up: Some(up),
                down: DType::F32,
            };
            let gate_up = |min| {
                Emulation::uniform_by_part(
                    |p| {
                        if p == Part::ExpertsGateUp {
                            int8_min(min)
                        } else {
                            LinearEmu::F32
                        }
                    },
                    Round::None,
                )
            };
            let stored = run_moe(Some(gate_up(MinSum::Stored)), &[], banks)
                .unwrap_or_else(|e| panic!("{gate:?} gate, {up:?} up: {e}"));
            let decoded = run_moe(Some(gate_up(MinSum::None)), &[], banks).unwrap();
            assert_eq!(stored != decoded, moves, "{gate:?} gate, {up:?} up");
        }
    }

    /// A dispatch of the attention at op 6, with `kv` the KV format it read.
    fn attn_tag(
        prec: Option<Precision>,
        rounds: Option<Rounds>,
        kv: DType,
        kernel: &'static str,
    ) -> DispatchTag {
        DispatchTag {
            kv: Some(kv),
            kernel,
            ..tag(
                Phase::Prefill,
                OpRole::Attention,
                "Attention",
                6,
                Part::Whole,
                prec,
                rounds,
            )
        }
    }

    fn attn(k: KvRead, p: Round, kv_tile: Option<u32>) -> Precision {
        Precision::Attention {
            q: Round::F16,
            k,
            v: KvRead::Stored,
            s: Round::None,
            p,
            acc: Acc::F32,
            q_scaled: false,
            kv_tile,
        }
    }

    /// An attention op's table entry follows its declaration and the roundings its other
    /// dispatches wrote, and an op that declared two precisions is refused.
    #[test]
    fn an_attention_op_is_emulated_as_declared() {
        let flash = attn(KvRead::F16Inline, Round::F16, Some(64));
        let r = report(&[attn_tag(Some(flash), None, DType::Q8_0, "attn_flash")]);
        let e = Emulation::from_report(&r).unwrap();
        assert_eq!(
            e.attention(Phase::Prefill, 7, 0, 6),
            Some(AttnEmu {
                q: Round::F16,
                k: Round::F16,
                p: Round::F16,
                kv_tile: Some(64),
                ..AttnEmu::F32
            })
        );
        // The dequantize prepass's scratch rounds the side that reads it as stored.
        let r = report(&[
            attn_tag(
                Some(attn(KvRead::Stored, Round::None, None)),
                None,
                DType::Q8_0,
                "attn_kv",
            ),
            attn_tag(None, Some(Rounds::KvDequantF16), DType::Q8_0, "dequant"),
        ]);
        let a = Emulation::from_report(&r)
            .unwrap()
            .attention(Phase::Prefill, 7, 0, 6)
            .unwrap();
        assert_eq!((a.k, a.v), (Round::F16, Round::F16));
        // Two precisions in one op across a merged report.
        let r = report(&[
            attn_tag(
                Some(attn(KvRead::Stored, Round::None, None)),
                None,
                DType::F16,
                "a",
            ),
            attn_tag(Some(flash), None, DType::F16, "b"),
        ]);
        let err = Emulation::from_report(&r).unwrap_err();
        assert!(matches!(err, Refusal::Conflicted(_)), "{err}");
        // A graph the report filed no attention in has no entry.
        let e = Emulation::from_report(&report(&[attn_tag(Some(flash), None, DType::F16, "a")]))
            .unwrap();
        assert_eq!(e.attention(Phase::Decode, 7, 0, 6), None);
    }

    /// A multi-head latent attention op declaring a rounding is refused when the table is built.
    #[test]
    fn an_mla_op_declaring_a_rounding_is_refused() {
        let mla = |p| DispatchTag {
            op: "Mla",
            ..attn_tag(Some(p), None, DType::F16, "mla")
        };
        let f32s = Precision::Attention {
            q: Round::None,
            k: KvRead::Stored,
            v: KvRead::Stored,
            s: Round::None,
            p: Round::None,
            acc: Acc::F32,
            q_scaled: false,
            kv_tile: None,
        };
        let e = Emulation::from_report(&report(&[mla(f32s)])).unwrap();
        assert_eq!(e.attention(Phase::Prefill, 7, 0, 6), Some(AttnEmu::F32));
        let err = Emulation::from_report(&report(&[mla(attn(KvRead::Stored, Round::F16, None))]))
            .unwrap_err();
        assert!(
            matches!(&err, Refusal::Unsupported { why, .. } if why.contains("Mla")),
            "{err}"
        );
    }

    /// An exempt f32 router (`OpRole::Router` on `Op::MoeRoute` or `Part::Router` of `Op::MoeFfn`)
    /// is emulated as `LinearEmu::F32`, while a router declared int8 conflicts and is refused.
    #[test]
    fn router_role_emulates_f32_and_refuses_int8_router_conflict() {
        let f32_w = linear(Act::F32, Weight::F32);
        let int8 = linear(
            Act::Int8 {
                quant: PLAIN,
                fused: false,
            },
            Weight::Int8Codes {
                min: MinSum::Stored,
            },
        );
        let router_tag = DispatchTag {
            router_row: true,
            kernel: "linear_f32r_v4",
            ..tag(
                Phase::Prefill,
                OpRole::Router,
                "MoeRoute",
                2,
                Part::Whole,
                Some(f32_w),
                None,
            )
        };
        let moe_router = DispatchTag {
            router_row: true,
            kernel: "linear_f32r_v4",
            ..tag(
                Phase::Prefill,
                OpRole::Router,
                "MoeFfn",
                3,
                Part::Router,
                Some(f32_w),
                None,
            )
        };
        let moe_experts = tag(
            Phase::Prefill,
            OpRole::Linear,
            "MoeFfn",
            3,
            Part::ExpertsGateUp,
            Some(int8),
            None,
        );
        let r = report(&[router_tag, moe_router, moe_experts]);
        assert!(!r.prefill.mixed(), "{r}");
        let e = Emulation::from_report(&r).unwrap();
        assert_eq!(
            e.linear(Phase::Prefill, 7, 0, 2, Part::Whole),
            Some(LinearEmu::F32)
        );
        assert_eq!(
            e.linear(Phase::Prefill, 7, 0, 3, Part::Router),
            Some(LinearEmu::F32)
        );
        assert_eq!(
            e.linear(Phase::Prefill, 7, 0, 3, Part::ExpertsGateUp)
                .unwrap()
                .act,
            ActEmu::Int8(PLAIN)
        );

        let bad_router = tag(
            Phase::Prefill,
            OpRole::Router,
            "MoeFfn",
            3,
            Part::Router,
            Some(int8),
            None,
        );
        let r_bad = report(&[bad_router, moe_experts]);
        assert!(matches!(
            Emulation::from_report(&r_bad),
            Err(Refusal::Conflicted(c)) if c == [(Phase::Prefill, 7, 3, Part::Router)]
        ));
    }

    /// A dense Linear over an F32-stored weight beside int8 Linears does not mix the phase, and
    /// is still emulated as what it computed in, `LinearEmu::F32`.
    #[test]
    fn an_f32_stored_linear_beside_int8_is_unmixed_and_emulates_f32() {
        let f32_stored = tag(
            Phase::Prefill,
            OpRole::Linear,
            "Linear",
            2,
            Part::Whole,
            Some(linear(Act::F32, Weight::F32)),
            None,
        );
        let int8 = tag(
            Phase::Prefill,
            OpRole::Linear,
            "Linear",
            3,
            Part::Whole,
            Some(linear(
                Act::Int8 {
                    quant: PLAIN,
                    fused: false,
                },
                Weight::Int8Codes {
                    min: MinSum::Stored,
                },
            )),
            None,
        );
        let r = report(&[f32_stored, int8]);
        assert!(!r.prefill.mixed(), "{r}");
        let e = Emulation::from_report(&r).unwrap();
        assert_eq!(
            e.linear(Phase::Prefill, 7, 0, 2, Part::Whole),
            Some(LinearEmu::F32)
        );
        assert_eq!(
            e.linear(Phase::Prefill, 7, 0, 3, Part::Whole).unwrap().act,
            ActEmu::Int8(PLAIN)
        );
    }

    #[test]
    fn data_type_profiles_are_canonical_distinct_and_keep_routers_f32() {
        let mut seen_names = HashSet::new();
        let mut seen_fps = HashSet::new();
        for profile in DataTypeProfile::ALL {
            assert!(
                seen_names.insert(profile.name()),
                "duplicate profile name {}",
                profile.name()
            );
            assert_eq!(DataTypeProfile::from_name(profile.name()), Some(profile));
            assert_eq!(profile.to_string(), profile.name());
            let fp = profile.spec_fingerprint();
            assert!(
                seen_fps.insert(fp.clone()),
                "duplicate spec fingerprint for {}: {fp}",
                profile.name()
            );
            let e = Emulation::for_profile(profile);
            assert_eq!(
                e.linear(Phase::Prefill, 0, 0, 0, Part::Router),
                Some(LinearEmu::F32),
                "{}: router must stay f32",
                profile.name()
            );
            assert_eq!(
                e.router(Phase::Prefill, 0, 0, 0),
                Some(LinearEmu::F32),
                "{}: lone MoeRoute must stay f32",
                profile.name()
            );
            for part in [Part::ExpertsGateUp, Part::ExpertsDown] {
                let l = e.linear(Phase::Prefill, 0, 0, 0, part).unwrap();
                assert_eq!(
                    l.weight,
                    Round::None,
                    "{}: {part:?} must not request weight rounding that moe_emu refuses",
                    profile.name()
                );
            }
        }
        assert_eq!(DataTypeProfile::from_name("unknown"), None);
        // F32 profile rounds nothing at all.
        let f32_e = DataTypeProfile::F32.emulation();
        assert_eq!(
            f32_e.linear(Phase::Prefill, 0, 0, 0, Part::Whole),
            Some(LinearEmu::F32)
        );
        assert_eq!(f32_e.attention(Phase::Prefill, 0, 0, 0), Some(AttnEmu::F32));
        assert_eq!(f32_e.kv_source(Phase::Prefill, 0, 0, 0), Round::None);
        assert_eq!(DataTypeProfile::F32.kv_dtype(), None);
        // KV8 profile rounds KV source to f16 and overrides KV storage to q8_0.
        let kv8 = DataTypeProfile::Kv8.emulation();
        assert_eq!(kv8.kv_source(Phase::Prefill, 0, 0, 0), Round::F16);
        assert_eq!(
            DataTypeProfile::Kv8.kv_dtype(),
            Some((DType::Q8_0, DType::Q8_0))
        );
        let a = kv8.attention(Phase::Prefill, 0, 0, 0).unwrap();
        assert_eq!((a.q, a.k, a.v), (Round::F16, Round::F16, Round::F16));
    }
}
