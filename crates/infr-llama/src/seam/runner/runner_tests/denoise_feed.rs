//! A canvas run of the emulated reference held op by op to what a card's tap captured: each op's
//! values are compared with the card's and replaced by them, so that every op reads what the
//! card's read.

use super::denoise::{MAX_CTX, NE, NFF};
use infr_core::DType;
use infr_core::graph::{Graph, Op};
use infr_core::precision::{Math, OpEntry, Phase, PrecisionReport, graph_id};
use infr_cpu::op_probe::{Probe, Site};
use infr_vulkan::op_tap::Tapped;
use std::collections::{BTreeMap, BTreeSet};
use std::sync::Arc;

/// An output of an op of a forward, as the table and the probe number them; the graph's tensor
/// ids are not the card's.
pub(super) type Written = (Phase, u64, u32, usize, usize);

/// What the card wrote to one output.
struct CardOutput {
    dtype: DType,
    bytes: Arc<Vec<u8>>,
    /// Computed by a Linear that accumulates int8 activations.
    int8: bool,
    /// Computed so in a declared order, with nothing but an addition of its own behind it.
    exact: bool,
    /// The largest rounding bound of the unit's ops up to and including the ops that wrote this
    /// output. A fused epilogue (a GEMM writing its softcap or residual in the same dispatch) is
    /// one output the unit's ops together produced, so it is held to the widest bound of the ops
    /// behind it, not to the last one alone; an output of an earlier op keeps that op's bound.
    bound: f32,
}

impl CardOutput {
    /// The values written: an f32 slot's bits as they are, an f16 one widened.
    fn values(&self) -> Vec<f32> {
        match self.dtype {
            DType::F32 | DType::I32 => self
                .bytes
                .as_chunks::<4>()
                .0
                .iter()
                .map(|&b| f32::from_le_bytes(b))
                .collect(),
            DType::F16 => self
                .bytes
                .as_chunks::<2>()
                .0
                .iter()
                .map(|&b| half::f16::from_le_bytes(b).to_f32())
                .collect(),
            other => panic!("the card wrote {other:?}"),
        }
    }
}

fn is_int8(entry: &OpEntry) -> bool {
    !entry.math.is_empty()
        && entry
            .math
            .iter()
            .all(|m| matches!(m.1.math(), Math::Int8(_)))
}

/// Whether `report` declares the order of an int8 Linear of a canvas step.
pub(super) fn declares_int8_order(report: &PrecisionReport) -> bool {
    let ops = report.denoise.ops.values();
    ops.into_iter().any(|e| is_int8(e) && !e.orders.is_empty())
}

/// Panic unless the tap holds every op of every forward the run ran, `forwards` of them in each
/// phase of [`Phase::ALL`].
pub(super) fn assert_every_op_tapped(
    tapped: &Tapped,
    report: &PrecisionReport,
    forwards: [usize; Phase::ALL.len()],
) {
    let mut held: BTreeMap<(Phase, u64, u32), (usize, BTreeSet<usize>)> = BTreeMap::new();
    for unit in &tapped.units {
        let key = (unit.phase, graph_id(&unit.graph), unit.forward);
        let (_, ops) = held
            .entry(key)
            .or_insert((unit.graph.ops.len(), BTreeSet::new()));
        ops.extend(unit.ops.iter().copied());
    }
    for (phase, expected) in Phase::ALL.into_iter().zip(forwards) {
        let graphs = &report.phase(phase).graph_forwards;
        let ran: usize = graphs.values().map(|f| f.run as usize).sum();
        assert_eq!(ran, expected, "{phase:?} forwards");
        for (&graph, f) in graphs {
            for forward in 0..f.run {
                let (len, ops) = held
                    .remove(&(phase, graph, forward))
                    .unwrap_or_else(|| panic!("{phase:?} forward {forward} was not tapped"));
                assert_eq!(
                    ops,
                    (0..len).collect(),
                    "the ops tapped of {phase:?} forward {forward}"
                );
            }
        }
    }
    assert!(held.is_empty(), "tapped beside the run: {:?}", held.keys());
}

/// What one output of the emulation stood off the card's.
pub(super) struct Gap {
    pub(super) written: Written,
    pub(super) op: &'static str,
    pub(super) int8: bool,
    pub(super) exact: bool,
    /// The largest difference, relative to the output's largest magnitude; `0` or `1` for an
    /// output held to the card's bits.
    pub(super) apart: f32,
    /// The most that `apart` may be.
    pub(super) bound: f32,
}

/// The probe that compares and feeds.
pub(super) struct Feed {
    card: BTreeMap<Written, CardOutput>,
    pub(super) gaps: Vec<Gap>,
    /// The outputs written short of their declared size: op, elements written and declared.
    pub(super) short: BTreeSet<(&'static str, usize, usize)>,
}

impl Feed {
    /// A feed of what `tapped` captured of the run `report` describes.
    pub(super) fn new(tapped: &Tapped, report: &PrecisionReport) -> Self {
        let mut card = BTreeMap::new();
        for unit in &tapped.units {
            let id = graph_id(&unit.graph);
            let entry = |op: usize| report.phase(unit.phase).ops.get(&(id, op as u32));
            let declared =
                |op: usize| entry(op).is_some_and(|e| is_int8(e) && !e.orders.is_empty());
            let exact = unit.ops.iter().any(|&op| declared(op))
                && unit
                    .ops
                    .iter()
                    .all(|&op| declared(op) || matches!(unit.graph.ops[op], Op::Add { .. }));
            let int8 = unit.ops.iter().any(|&op| entry(op).is_some_and(is_int8));
            for (tensor, bytes) in &unit.outputs {
                // An in-place fused epilogue (a `Linear` writing the softcap into its own dst) has
                // the unit's ops writing the same tensor: the output is that of the LAST writer,
                // which is where the op-by-op emulation stops writing it.
                let (at, op, position) = unit
                    .ops
                    .iter()
                    .enumerate()
                    .rev()
                    .find_map(|(at, &op)| {
                        let written = unit.graph.ops[op].io().1;
                        written
                            .iter()
                            .position(|t| t == tensor)
                            .map(|p| (at, op, p))
                    })
                    .expect("an op of the unit writes its output");
                // Only the ops up to this writer produced it, so the bound is theirs alone.
                let bound = unit.ops[..=at]
                    .iter()
                    .map(|&op| rounding(&unit.graph.ops[op]))
                    .fold(0.0, f32::max);
                let written = (unit.phase, id, unit.forward, op, position);
                let output = CardOutput {
                    dtype: unit.graph.desc(*tensor).dtype,
                    bytes: bytes.clone(),
                    int8,
                    exact,
                    bound,
                };
                assert!(card.insert(written, output).is_none(), "{written:?} twice");
            }
        }
        Self {
            card,
            gaps: Vec::new(),
            short: BTreeSet::new(),
        }
    }

    /// Where the card wrote and nothing was compared.
    pub(super) fn left(&self) -> Vec<Written> {
        let met: BTreeSet<Written> = self.gaps.iter().map(|g| g.written).collect();
        let left = self.card.keys().filter(|w| !met.contains(w));
        left.copied().collect()
    }
}

/// How far `ours` stands from `theirs`, relative to `theirs`' largest magnitude: bit for bit
/// where `exact`, and beyond the half step of the card's store where `f16`.
fn apart(theirs: &[f32], ours: &[f32], exact: bool, f16: bool) -> f32 {
    assert_eq!(theirs.len(), ours.len());
    let pairs = theirs.iter().zip(ours);
    if exact {
        let differ = pairs.into_iter().any(|(c, o)| c.to_bits() != o.to_bits());
        return f32::from(u8::from(differ));
    }
    let scale = theirs.iter().fold(0f32, |m, v| m.max(v.abs()));
    let step = if f16 { (-11f32).exp2() } else { 0.0 };
    let worst = pairs
        .into_iter()
        .map(|(&c, &o)| (c - o).abs() - c.abs() * step)
        // A NaN stays: `f32::max` would drop it.
        .fold(0f32, |m, d| if d.is_nan() || d > m { d } else { m });
    worst / scale.max(f32::MIN_POSITIVE)
}

/// The terms of the longest sum behind one element of what `op` writes, on this test's model.
fn longest_sum(op: &Op) -> usize {
    match *op {
        Op::Linear { in_f, .. } => in_f as usize,
        Op::Softmax { dim, .. } => dim as usize,
        // Over the keys and values that the context holds at most.
        Op::Attention { .. } => MAX_CTX,
        Op::MoeFfn { .. } => NFF,
        Op::MoeRoute { .. } | Op::RmsNorm { .. } | Op::RmsNormAdd { .. } => NE,
        // The per-head norms sum over one head.
        Op::QkNorm { head_dim, .. }
        | Op::QkNormRope { head_dim, .. }
        | Op::GatedRmsNorm { head_dim, .. } => head_dim as usize,
        _ => 1,
    }
}

/// The most ULPs allowed an elementwise op: what Vulkan's `exp`, `tanh` and their like may be
/// off by, with room to spare.
const BUILTIN_ULPS: usize = 16;

/// An f32 sum of `n` terms is off by about `n·2⁻²³` of its largest value, and what sums nothing
/// by the ULPs Vulkan allows its built-ins. An estimate over an output's largest magnitude, not
/// its terms', and so not a proof.
fn rounding(op: &Op) -> f32 {
    longest_sum(op).max(BUILTIN_ULPS) as f32 * f32::EPSILON
}

impl Probe for Feed {
    fn before(&mut self, _: Site, _: &Graph, _: &[Vec<f32>]) {}

    fn after(&mut self, site: Site, graph: &Graph, values: &mut [Vec<f32>]) {
        let op = &graph.ops[site.op];
        let at = |op: usize, position| (site.phase, site.graph, site.forward, op, position);
        for (position, tensor) in op.io().1.into_iter().enumerate() {
            let ours = &values[tensor.0 as usize];
            // A cache written in place holds no value here: its rows are compared below, as
            // what the op that feeds them wrote.
            if ours.is_empty() {
                assert_eq!(op.kind(), "WriteKv", "op {} holds no value", site.op);
                continue;
            }
            // What the card's ops read in place of ours, put there once all is compared.
            let mut fed = ours.clone();

            // The cache rows the card stored of this value.
            for (writer, later) in graph.ops.iter().enumerate().skip(site.op + 1) {
                let &Op::WriteKv {
                    src,
                    rows,
                    row_stride,
                    pos,
                    src_off,
                    src_stride,
                    bias,
                    ..
                } = later
                else {
                    if later.io().1.contains(&tensor) {
                        break;
                    }
                    continue;
                };
                if src != tensor {
                    continue;
                }
                assert!(bias.is_none(), "a biased cache write");
                let written = at(writer, 0);
                let card = &self.card[&written];
                let theirs = card.values();
                let (rows, width, pos) = (rows as usize, row_stride as usize, pos as usize);
                let step = match src_stride {
                    0 => width,
                    stride => stride as usize,
                };
                let row_of =
                    |r: usize| r * step + src_off as usize..r * step + src_off as usize + width;
                let stored = &theirs[pos * width..(pos + rows) * width];
                let mine: Vec<f32> = (0..rows).flat_map(|r| ours[row_of(r)].to_vec()).collect();
                self.gaps.push(Gap {
                    written,
                    op: later.kind(),
                    int8: false,
                    exact: false,
                    apart: apart(stored, &mine, false, card.dtype == DType::F16),
                    bound: rounding(op),
                });
                for (r, row) in stored.chunks(width).enumerate() {
                    fed[row_of(r)].copy_from_slice(row);
                }
            }

            let written = at(site.op, position);
            if let Some(card) = self.card.get(&written) {
                let theirs = card.values();
                // A tensor may be declared larger than what its op writes: the CPU holds what
                // is written, which is all that a later op of its can read.
                assert!(ours.len() <= theirs.len(), "{written:?} {}", op.kind());
                if ours.len() < theirs.len() {
                    self.short.insert((op.kind(), ours.len(), theirs.len()));
                }
                let theirs = &theirs[..ours.len()];
                // Token and expert ids are u32 bit patterns in f32 slots.
                let ids = card.dtype == DType::I32
                    || matches!(op, Op::Argmax { .. })
                    || (matches!(op, Op::MoeRoute { .. }) && position == 0);
                let exact = card.exact || ids;
                self.gaps.push(Gap {
                    written,
                    op: op.kind(),
                    int8: card.int8,
                    exact,
                    apart: apart(theirs, ours, exact, card.dtype == DType::F16),
                    bound: if exact { 0.0 } else { card.bound },
                });
                fed.copy_from_slice(theirs);
            }
            values[tensor.0 as usize] = fed;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use infr_core::TensorId;
    use infr_core::precision::{DispatchTag, Inconsistent, Untagged, graph_id};
    use infr_core::tensor::TensorDesc;
    use infr_vulkan::op_tap::TappedUnit;

    /// An in-place fused epilogue (a `Linear` immediately followed by `Softcap(x = dst, dst =
    /// dst)`) has both of the unit's ops writing the same tensor: the unit's output belongs to the
    /// LAST writer (where the op-by-op emulation stops writing it) and is held to the widest bound
    /// of the unit's ops up to that writer, so the emulated softcap is compared against the card's
    /// fused output.
    #[test]
    fn an_in_place_fused_softcap_output_is_the_last_writers_with_the_units_bound() {
        const IN_F: u32 = 64;
        const OUT_F: u32 = 4;
        let mut g = Graph::new();
        let x = g.input(TensorDesc::new(vec![1, IN_F as usize], DType::F32));
        let w = g.weight(TensorDesc::new(
            vec![OUT_F as usize, IN_F as usize],
            DType::F32,
        ));
        let d = g.internal(TensorDesc::new(vec![OUT_F as usize], DType::F32));
        g.push(Op::Linear {
            x,
            weight: w,
            dst: d,
            m: 1,
            in_f: IN_F,
            out_f: OUT_F,
            w_off: 0,
        });
        g.push(Op::Softcap {
            x: d,
            dst: d,
            cap: 30.0,
            n: OUT_F,
        });
        let id = graph_id(&g);
        let card: Vec<f32> = vec![1.0, 2.0, -3.0, 4.0];
        let bytes: Vec<u8> = card.iter().flat_map(|v| v.to_le_bytes()).collect();
        let tapped = Tapped {
            units: vec![TappedUnit {
                phase: Phase::Denoise,
                forward: 0,
                live_pos: None,
                graph: Arc::new(g.clone()),
                ops: vec![0, 1],
                inputs: Vec::new(),
                outputs: vec![(d, Arc::new(bytes))],
            }],
            untapped: Vec::new(),
        };
        let report = PrecisionReport::from_tags(
            std::iter::empty::<&DispatchTag>(),
            std::iter::empty::<&Untagged>(),
            std::iter::empty::<&Inconsistent>(),
        );
        let mut feed = Feed::new(&tapped, &report);
        let unit_bound = IN_F as f32 * f32::EPSILON;
        assert_eq!(feed.card.len(), 1);
        assert!(
            feed.card.contains_key(&(Phase::Denoise, id, 0, 1, 0)),
            "filed at {:?}",
            feed.card.keys().collect::<Vec<_>>()
        );
        assert_eq!(feed.card[&(Phase::Denoise, id, 0, 1, 0)].bound, unit_bound);

        // Emulated op by op: the Linear's own output is not compared (the card wrote nothing
        // there to compare) and keeps our values; the Softcap's output is compared against the
        // card's fused value at the unit's bound, and the card's values are fed in.
        let ours = vec![0.25f32, 0.5, 0.75, 1.0];
        let mut values = vec![Vec::new(), Vec::new(), ours.clone()];
        let site = |op| Site {
            phase: Phase::Denoise,
            graph: id,
            forward: 0,
            op,
        };
        feed.after(site(0), &g, &mut values);
        assert!(
            feed.gaps.is_empty(),
            "the Linear was compared against the fused unit"
        );
        assert_eq!(values[d.0 as usize], ours);
        feed.after(site(1), &g, &mut values);
        assert_eq!(feed.gaps.len(), 1);
        let gap = &feed.gaps[0];
        assert_eq!(gap.written, (Phase::Denoise, id, 0, 1, 0));
        assert_eq!(gap.op, "Softcap");
        assert_eq!(gap.bound, unit_bound);
        assert_eq!(values[d.0 as usize], card);
        let _: TensorId = d;
    }

    /// An output written by an earlier op of the unit keeps that op's own bound: the wider bound of
    /// a later op belongs only to the output the later op wrote.
    #[test]
    fn an_earlier_output_of_a_unit_keeps_its_own_bound() {
        const NE: u32 = 64;
        const ROWS: u32 = 4;
        const N: u32 = ROWS * NE;
        let mut g = Graph::new();
        let x = g.input(TensorDesc::new(
            vec![ROWS as usize, NE as usize],
            DType::F32,
        ));
        let w = g.weight(TensorDesc::new(vec![NE as usize], DType::F32));
        let sum = g.internal(TensorDesc::new(vec![N as usize], DType::F32));
        let y = g.internal(TensorDesc::new(vec![N as usize], DType::F32));
        g.push(Op::Add {
            a: x,
            b: x,
            dst: sum,
            n: N,
        });
        g.push(Op::RmsNorm {
            x: sum,
            weight: w,
            dst: y,
            rows: ROWS,
            dim: NE,
            eps: 1e-6,
        });
        let id = graph_id(&g);
        let bytes: Arc<Vec<u8>> = Arc::new(vec![0u8; N as usize * 4]);
        let tapped = Tapped {
            units: vec![TappedUnit {
                phase: Phase::Denoise,
                forward: 0,
                live_pos: None,
                graph: Arc::new(g),
                ops: vec![0, 1],
                inputs: Vec::new(),
                outputs: vec![(sum, bytes.clone()), (y, bytes)],
            }],
            untapped: Vec::new(),
        };
        let report = PrecisionReport::from_tags(
            std::iter::empty::<&DispatchTag>(),
            std::iter::empty::<&Untagged>(),
            std::iter::empty::<&Inconsistent>(),
        );
        let feed = Feed::new(&tapped, &report);
        let bound_of = |op| feed.card[&(Phase::Denoise, id, 0, op, 0)].bound;
        assert_eq!(bound_of(0), 16.0 * f32::EPSILON, "the Add's own output");
        assert_eq!(
            bound_of(1),
            NE as f32 * f32::EPSILON,
            "the RmsNorm's output keeps the wider bound of the pair"
        );
    }
}
