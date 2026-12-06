//! Plan 23's emulated reference: which roundings the CPU's reference mode applies, op by op, so
//! that it computes what a GPU run declared it computed (`infr_core::op_math`), built from that
//! run's op-math report ([`Emulation::from_report`]). The roundings themselves are
//! `infr_core::emulate`'s; [`CpuBackend::reference_emulating`](crate::CpuBackend::reference_emulating)
//! applies them.
//!
//! Emulated today: a Linear's activations (rounded to f16 or bf16, or through the GPU's int8
//! quantizer, decoded as its consumers read it) and its weights (rounded to the f16 or bf16
//! operand a kernel stages them as), for dense Linears, a routed-expert FFN's router and expert
//! parts and a lone router; and the rounding of a KV store's source. Attention is filed but not
//! yet emulated ([`Emulation::pending`]). A min-carrying weight's term against the stored block
//! sum (`sact`) is not emulated: the int8 activation is decoded element by element.

use crate::linear_tap::{uses_q8_32, ActSim};
use infr_core::emulate::{self, Unsupported, LO_DIV};
use infr_core::graph::Graph;
use infr_core::op_math::{
    classify, graph_id, Act, Int8Block, Int8Quant, Int8Variant, OpMathReport, OpRole, Part, Phase,
    Precision, Round, Rounds, Weight,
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
    /// A candidate quantizer under study, for the CPU's quantized weights only: `q8` where the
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
}

impl LinearEmu {
    /// The f32 reference: nothing rounded.
    pub const F32: LinearEmu = LinearEmu {
        act: ActEmu::None,
        weight: Round::None,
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
        let weight = match weight {
            Weight::Widened | Weight::Int8Codes => Round::None,
            Weight::F16 { exact: false } => Round::F16,
            Weight::Bf16 { exact: false } => Round::Bf16,
            Weight::F16 { exact: true } | Weight::Bf16 { exact: true } => Round::None,
            Weight::Fp8 => return Err("FP8 weights are not emulated".into()),
        };
        Ok(LinearEmu { act, weight })
    }

    /// Whether this leaves a Linear on a weight of `dt` exactly as the reference computes it.
    pub(crate) fn is_identity(&self, dt: DType) -> bool {
        let act = match self.act {
            ActEmu::None => true,
            ActEmu::Candidate { .. } => is_float(dt),
            ActEmu::Round(_) | ActEmu::Int8(_) => false,
        };
        act && self.weight == Round::None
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
    let block = match q.block {
        Int8Block::B32 => emulate::BLOCK,
        Int8Block::Row => row.len().max(1),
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
    Ok(out)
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

/// Why [`Emulation::from_report`] refuses a GPU run.
#[derive(Clone, Debug, PartialEq)]
pub enum Refusal {
    /// Ops whose kernels declared more than one precision in the run, which one table cannot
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
                "{} ops declared two precisions in one run, first {:?}",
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

/// The roundings an emulated reference applies, by op.
#[derive(Clone, Debug, Default)]
pub struct Emulation {
    /// Each Linear's, and each part of a routed-expert FFN's, emulation.
    linears: HashMap<(Phase, u64, u32, Part), LinearEmu>,
    /// Each KV store's source rounding.
    kv_source: HashMap<OpKey, Round>,
    /// Every op the report filed.
    known: HashSet<OpKey>,
    /// One emulation for every Linear (by part) and KV store, ahead of the maps:
    /// [`Self::uniform_by_part`].
    uniform: Option<(HashMap<Part, LinearEmu>, Round)>,
    /// Attention ops the report filed, which this emulation leaves at f32.
    pending: Vec<(Phase, u64, u32, &'static str)>,
}

impl Emulation {
    /// The emulation of the GPU run `report` describes, or why it cannot be one.
    pub fn from_report(report: &OpMathReport) -> Result<Emulation, Refusal> {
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
            for (&(graph, index), op) in &report.phase(phase).ops {
                let unsupported = |why: String| Refusal::Unsupported {
                    phase,
                    graph,
                    index,
                    why,
                };
                e.known.insert((phase, graph, index));
                match op.role {
                    OpRole::Linear => {
                        for &(part, precision, _) in &op.math {
                            let l = LinearEmu::from_precision(precision).map_err(unsupported)?;
                            if op.name != "Linear" && l.weight != Round::None {
                                return Err(unsupported(format!(
                                    "{} rounds its {part:?} weights to {:?}, which the expert \
                                     and router decode does not emulate",
                                    op.name, l.weight
                                )));
                            }
                            e.linears.insert((phase, graph, index, part), l);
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
                                e.kv_source.insert((phase, graph, index), src);
                            }
                            (Some(_), Some(_)) => {
                                return Err(unsupported(
                                    "the KV store rounds its source two ways".into(),
                                ))
                            }
                        }
                    }
                    OpRole::Attention => e.pending.push((phase, graph, index, op.name)),
                }
            }
        }
        Ok(e)
    }

    /// One emulation for every Linear (and every part of every routed-expert FFN) and one source
    /// rounding for every KV store, whatever graph or phase they are in.
    pub fn uniform(linear: LinearEmu, kv_source: Round) -> Emulation {
        Self::uniform_by_part(|_| linear, kv_source)
    }

    /// [`Self::uniform`] with each part's emulation `linear(part)`: a dense Linear and a lone
    /// router are [`Part::Whole`].
    pub fn uniform_by_part(linear: impl Fn(Part) -> LinearEmu, kv_source: Round) -> Emulation {
        Emulation {
            uniform: Some((PARTS.iter().map(|&p| (p, linear(p))).collect(), kv_source)),
            ..Emulation::default()
        }
    }

    /// How the op at `index` of a graph with id `graph`, run in `phase`, emulates `part`; `None`
    /// when the report filed no precision for that part, which a backend about to compute it must
    /// refuse: [`Self::check_graph`] checks ops, not their parts.
    pub(crate) fn linear(
        &self,
        phase: Phase,
        graph: u64,
        index: u32,
        part: Part,
    ) -> Option<LinearEmu> {
        match &self.uniform {
            Some((parts, _)) => Some(parts[&part]),
            None => self.linears.get(&(phase, graph, index, part)).copied(),
        }
    }

    /// The rounding the KV store at `index` applies to its source.
    pub(crate) fn kv_source(&self, phase: Phase, graph: u64, index: u32) -> Round {
        match &self.uniform {
            Some((_, r)) => *r,
            None => self
                .kv_source
                .get(&(phase, graph, index))
                .copied()
                .unwrap_or(Round::None),
        }
    }

    /// The attention ops the report filed, which this emulation leaves at f32 for now:
    /// `(phase, graph, index, op)`.
    pub fn pending(&self) -> &[(Phase, u64, u32, &'static str)] {
        &self.pending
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

#[cfg(test)]
mod tests {
    use super::*;
    use infr_core::op_math::{Acc, DispatchTag, Inconsistent, KvRead, QRound, ScaleType, Untagged};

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
        }
    }

    fn report(tags: &[DispatchTag]) -> OpMathReport {
        OpMathReport::from_tags(tags, &[], &[])
    }

    #[test]
    fn a_report_becomes_a_table_by_phase_graph_index_and_part() {
        let int8 = linear(
            Act::Int8 {
                quant: PLAIN,
                fused: false,
            },
            Weight::Int8Codes,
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
                }),
                None,
            ),
        ]);
        let e = Emulation::from_report(&r).unwrap();
        assert_eq!(
            e.linear(Phase::Prefill, 7, 3, Part::Whole),
            Some(LinearEmu {
                act: ActEmu::Round(Round::F16),
                weight: Round::F16
            })
        );
        assert_eq!(
            e.linear(Phase::Decode, 7, 3, Part::Whole).unwrap().act,
            ActEmu::Int8(PLAIN)
        );
        assert_eq!(
            e.linear(Phase::Decode, 7, 5, Part::ExpertsDown)
                .unwrap()
                .act,
            ActEmu::Int8(PLAIN)
        );
        assert_eq!(e.linear(Phase::Decode, 7, 5, Part::Router), None);
        assert_eq!(e.linear(Phase::Decode, 8, 3, Part::Whole), None);
        assert_eq!(e.kv_source(Phase::Decode, 7, 4), Round::F16);
        assert_eq!(e.kv_source(Phase::Prefill, 7, 4), Round::None);
        assert_eq!(e.pending(), [(Phase::Decode, 7, 6, "Attention")]);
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
        };
        let r = OpMathReport::from_tags(&[], &[], &[bad]);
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
        let r = OpMathReport::from_tags(&[], &[u], &[]);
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
                    e.linear(phase, 3, 9, part),
                    Some(want),
                    "{phase:?} {part:?}"
                );
            }
            assert_eq!(e.kv_source(phase, 3, 9), Round::Bf16);
        }
        assert!(e.pending().is_empty());
    }

    /// One `Op::MoeFfn` run on an emulated reference of `emulation` (`None`: built from a report
    /// filing, for that op, each part in `parts` at f32), returning its output. Its banks are
    /// f32 with gate and up fused, or with `q8_up` an f32 gate bank and a Q8_0 up bank, split.
    fn run_moe(
        emulation: Option<Emulation>,
        parts: &[Part],
        q8_up: bool,
    ) -> infr_core::error::Result<Vec<f32>> {
        use infr_core::backend::{Backend, Bindings, BufferUsage};
        use infr_core::graph::{Activation, MoeGating, Op};
        use infr_core::tensor::TensorDesc;
        let (ne, n_expert, n_used, nff) = (32usize, 4usize, 2usize, 16usize);
        let mut g = Graph::new();
        let xi = g.input(TensorDesc::new(vec![1, ne], DType::F32));
        let ri = g.weight(TensorDesc::new(vec![n_expert, ne], DType::F32));
        let gate_rows = if q8_up { nff } else { 2 * nff };
        let gui = g.weight(TensorDesc::new(vec![n_expert, gate_rows, ne], DType::F32));
        let ui = g.weight(TensorDesc::new(vec![n_expert, nff, ne], DType::Q8_0));
        let di = g.weight(TensorDesc::new(vec![n_expert, ne, nff], DType::F32));
        let yi = g.output(TensorDesc::new(vec![1, ne], DType::F32));
        g.push(Op::MoeFfn {
            x: xi,
            router_x: xi,
            router: ri,
            gate_exps: gui,
            up_exps: if q8_up { ui } else { gui },
            down_exps: di,
            down_scale: None,
            fused_gate_up: !q8_up,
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
                acc: infr_core::op_math::Acc::F32,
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
        );
        let upload = |n: usize, step: f32, usage| {
            let v: Vec<f32> = (0..n).map(|i| (i as f32 * step).sin()).collect();
            let b = be.alloc(n * 4, usage).unwrap();
            be.upload(b.as_ref(), bytemuck::cast_slice(&v)).unwrap();
            b
        };
        let xb = upload(ne, 0.11, BufferUsage::Activations);
        let rb = upload(n_expert * ne, 0.37, BufferUsage::Weights);
        let gub = upload(n_expert * gate_rows * ne, 0.017, BufferUsage::Weights);
        let db = upload(n_expert * ne * nff, 0.029, BufferUsage::Weights);
        let up: Vec<f32> = (0..n_expert * nff * ne)
            .map(|i| (i as f32 * 0.023).cos())
            .collect();
        let mut up_q8 = vec![0u8; infr_gguf::nbytes(DType::Q8_0, up.len())];
        crate::kvquant::quantize_q8_0_row(&up, &mut up_q8);
        let ub = be.alloc(up_q8.len(), BufferUsage::Weights).unwrap();
        be.upload(ub.as_ref(), &up_q8).unwrap();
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
            },
            Round::None,
        );
        let f32s = || Some(Emulation::uniform(LinearEmu::F32, Round::None));
        let plain = run_moe(f32s(), &[], true).unwrap();
        let emulated = run_moe(Some(candidate), &[], true).unwrap();
        assert_ne!(
            plain, emulated,
            "the Q8_0 up bank's activations were not simulated"
        );
        // Fused over f32 banks, the candidate leaves every GEMM alone.
        let fused = run_moe(f32s(), &[], false).unwrap();
        let candidate_fused = Emulation::uniform(
            LinearEmu {
                act: ActEmu::Candidate {
                    q8: sim,
                    q8_32: sim,
                },
                weight: Round::None,
            },
            Round::None,
        );
        assert_eq!(run_moe(Some(candidate_fused), &[], false).unwrap(), fused);
    }

    #[test]
    fn a_part_of_an_op_the_report_did_not_file_is_refused() {
        let all = [Part::Router, Part::ExpertsGateUp, Part::ExpertsDown];
        run_moe(None, &all, false).expect("every part filed");
        for missing in all {
            let parts: Vec<Part> = all.into_iter().filter(|&p| p != missing).collect();
            let err = run_moe(None, &parts, false)
                .expect_err("a part missing")
                .to_string();
            assert!(err.contains(&format!("filed no {missing:?}")), "{err}");
        }
    }

    #[test]
    fn a_weight_rounding_the_expert_decode_skips_is_refused() {
        for part in [Part::Router, Part::ExpertsGateUp, Part::ExpertsDown] {
            let e = Emulation::uniform_by_part(
                |p| LinearEmu {
                    act: ActEmu::None,
                    weight: if p == part { Round::Bf16 } else { Round::None },
                },
                Round::None,
            );
            let err = run_moe(Some(e), &[], false)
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
            false,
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
        };
        assert!(
            cand.is_identity(DType::F16),
            "a candidate leaves float weights alone"
        );
        assert!(!cand.is_identity(DType::Q4K));
        let half = LinearEmu {
            act: ActEmu::None,
            weight: Round::F16,
        };
        assert!(!half.is_identity(DType::F32));
    }
}
