//! The noise the int8 amplification test adds to an emulated reference, and the captures it
//! compares with the op tap's (`gpu_int8_amplification.rs`). The noise is the tap's own
//! differences on the same cell, per op, forward and row, moved onto other elements.

use super::op_tap::{Row, f16_index, row_width, values};
use infr_core::graph::{Graph, Op};
use infr_core::precision::{Act, Phase, Precision, PrecisionReport, Weight, graph_id};
use infr_core::{DType, TensorId};
use infr_cpu::op_probe::{Probe, Site};
use infr_vulkan::op_tap::Tapped;
use std::collections::{BTreeMap, BTreeSet, HashMap};
use std::rc::Rc;

/// A kind of op the noise is sized and chosen by.
pub struct Family {
    pub name: &'static str,
    /// Whether `op` is of this family on a model of that many tokens.
    pub has: fn(&Op, usize) -> bool,
}

/// Every family: an op another model adds takes an entry here.
pub const FAMILIES: &[Family] = &[
    Family {
        name: "RoPE",
        has: |op, _| matches!(op, Op::Rope { .. } | Op::QkNormRope { .. }),
    },
    Family {
        name: "Attention",
        has: |op, _| matches!(op, Op::Attention { .. }),
    },
    Family {
        name: "Norm",
        has: |op, _| {
            matches!(
                op,
                Op::RmsNorm { .. }
                    | Op::RmsNormAdd { .. }
                    | Op::QkNorm { .. }
                    | Op::GatedRmsNorm { .. }
            )
        },
    },
    Family {
        name: "Activation",
        has: |op, _| matches!(op, Op::GatedActFused { .. } | Op::GatedAct { .. }),
    },
    Family {
        name: "LmHead",
        has: |op, vocab| matches!(*op, Op::Linear { out_f, .. } if out_f as usize == vocab),
    },
];

/// The name of `op`'s family; `None` for an op the noise never touches.
pub fn family_of(op: &Op, vocab: usize) -> Option<&'static str> {
    FAMILIES.iter().find(|f| (f.has)(op, vocab)).map(|f| f.name)
}

/// An element's place in its row by magnitude is matched within this many places (and within the
/// same exponent binade), so that a difference lands on an element of the size it was measured on.
const RANK_BLOCK: usize = 64;

/// The exponent bits of `x` as `dtype` stores it: elements with the same key share one ULP.
fn binade(dtype: DType, x: f32) -> u32 {
    match dtype {
        DType::F16 => u32::from(half::f16::from_f32(x).to_bits() & 0x7c00),
        _ => x.to_bits() & 0x7f80_0000,
    }
}

/// What the tap measured on one row of one op's output: the difference of the GPU's value from
/// the emulation's for each element that differs, each with the element's place by magnitude.
#[derive(Clone, Debug, Default)]
pub struct RowDiff {
    pub total: usize,
    pub moved: Vec<(u32, f32)>,
    pub sq: f64,
    pub norm: f64,
}

/// An op of one forward: `(phase, graph id, forward, op index)`.
pub type OpKey = (Phase, u64, u32, usize);

/// The tap's differences, by op, one [`RowDiff`] a row of what the op wrote.
pub type Sizes = HashMap<OpKey, Vec<RowDiff>>;

/// The indices of `row` by ascending magnitude.
fn ranked(row: &[f32]) -> Vec<usize> {
    let mut order: Vec<usize> = (0..row.len()).collect();
    order.sort_unstable_by(|&a, &b| row[a].abs().total_cmp(&row[b].abs()).then(a.cmp(&b)));
    order
}

/// The differences of the row `gpu` from the row `emulated`.
fn row_diff(gpu: &[f32], emulated: &[f32]) -> RowDiff {
    let mut d = RowDiff {
        total: gpu.len(),
        ..RowDiff::default()
    };
    for &v in gpu {
        d.norm += f64::from(v).powi(2);
    }
    if gpu == emulated {
        return d;
    }
    for (rank, i) in ranked(emulated).into_iter().enumerate() {
        let by = gpu[i] - emulated[i];
        if by != 0.0 {
            d.moved.push((rank as u32, by));
            d.sq += f64::from(by).powi(2);
        }
    }
    d
}

fn floats(dtype: DType, bytes: &[u8]) -> Vec<f32> {
    values(dtype, bytes).0.iter().map(|&v| v as f32).collect()
}

/// The differences of every op with a family, from the units of `tapped` and the rows `rows`
/// compared from them, and the units outside every family that are not bit-equal, each with
/// whether any value differs (a signed zero is other bits and the same value). A fused RoPE and
/// cache write leaves only the cache: its rows are the op's, from the position it wrote at.
pub fn measure(rows: &[Row], tapped: &Tapped, vocab: usize) -> (Sizes, BTreeSet<String>) {
    assert_eq!(rows.len(), tapped.units.len(), "one row a unit");
    let mut sizes = Sizes::new();
    let mut outside = BTreeSet::new();
    for (r, unit) in rows.iter().zip(&tapped.units) {
        let graph = &unit.graph;
        let Some(op) = unit
            .ops
            .iter()
            .copied()
            .find(|&i| family_of(&graph.ops[i], vocab).is_some())
        else {
            if !r.emulated.bit_equal() {
                let by = match r.emulated.sq == 0.0 {
                    true => "bits only",
                    false => "values",
                };
                outside.insert(format!("{:?} {} ({by})", r.phase, r.family));
            }
            continue;
        };
        let written = graph.ops[op].io().1[0];
        let (k, first, count) = match unit.outputs.iter().position(|(t, _)| *t == written) {
            Some(k) => (k, 0, None),
            None => {
                let (last, pos) = unit
                    .ops
                    .iter()
                    .find_map(|&i| match graph.ops[i] {
                        Op::WriteKv { src, pos, .. } if src == written => Some((i, pos)),
                        _ => None,
                    })
                    .unwrap_or_else(|| panic!("op {op}'s output is neither read back nor stored"));
                let cache = graph.ops[last].io().1[0];
                let k = unit
                    .outputs
                    .iter()
                    .position(|(t, _)| *t == cache)
                    .expect("the cache the unit wrote");
                let width = row_width(graph, last + 1, cache);
                let m = graph.desc(written).numel() / width;
                (k, unit.live_pos.unwrap_or(pos) as usize, Some(m))
            }
        };
        let (tensor, gpu) = &unit.outputs[k];
        let dtype = graph.desc(*tensor).dtype;
        let width = row_width(graph, unit.ops.last().expect("an op") + 1, *tensor);
        let gpu = floats(dtype, gpu);
        let emulated = floats(dtype, &r.outputs[k].1);
        let count = count.unwrap_or(gpu.len() / width);
        let of = (first..first + count)
            .map(|row| {
                let at = row * width..(row + 1) * width;
                row_diff(&gpu[at.clone()], &emulated[at])
            })
            .collect();
        let key = (unit.phase, graph_id(graph), unit.forward, op);
        assert!(sizes.insert(key, of).is_none(), "op {op} measured twice");
    }
    (sizes, outside)
}

/// SplitMix64's output for `x`.
fn mix(x: u64) -> u64 {
    let mut z = x.wrapping_add(0x9e37_79b9_7f4a_7c15);
    z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
    z ^ (z >> 31)
}

/// `x` in (0, 1].
fn unit_interval(x: u64) -> f64 {
    ((x >> 11) + 1) as f64 / (1u64 << 53) as f64
}

/// The value of `dtype`, f16 or f32, next to `x` in the direction of `by`.
fn next(dtype: DType, x: f32, by: f32) -> f32 {
    if dtype != DType::F16 {
        return match by > 0.0 {
            true => x.next_up(),
            false => x.next_down(),
        };
    }
    let at = f16_index(half::f16::from_f32(x)) + if by > 0.0 { 1 } else { -1 };
    let bits = match at >= 0 {
        true => at as u16,
        false => 0x8000 | (-at) as u16,
    };
    half::f16::from_bits(bits).to_f32()
}

fn stored_as(dtype: DType, x: f32) -> f32 {
    match dtype {
        DType::F16 => half::f16::from_f32(x).to_f32(),
        _ => x,
    }
}

/// `x`, as a tensor of `dtype` stores it, moved by `by` times `scale`. Where that is under the
/// type's resolution: at a scale of one or more, one value over; below it, one value over with
/// the probability that gives the same mean square.
fn moved_by(dtype: DType, x: f32, by: f32, scale: f64, h: u64) -> f32 {
    let base = stored_as(dtype, x);
    let by = (f64::from(by) * scale) as f32;
    // Adding a zero would turn a negative zero positive.
    if by == 0.0 {
        return base;
    }
    let target = stored_as(dtype, base + by);
    if target != base {
        return target;
    }
    let over = next(dtype, base, by);
    let share = (f64::from(by) / f64::from(over - base)).powi(2);
    match scale >= 1.0 || unit_interval(h) <= share {
        true => over,
        false => base,
    }
}

/// What the noise did to one family in one phase, beside what the tap measured on the same rows.
#[derive(Clone, Copy, Debug, Default)]
pub struct Applied {
    pub changed: usize,
    pub total: usize,
    pub sq: f64,
    pub norm: f64,
    pub measured: usize,
    pub measured_sq: f64,
    pub measured_norm: f64,
}

impl Applied {
    /// The share of elements changed, and of those the tap found differing.
    pub fn shares(&self) -> (f64, f64) {
        let t = self.total as f64;
        (self.changed as f64 / t, self.measured as f64 / t)
    }

    /// The relative RMS of the noise, and of the tap's differences.
    pub fn rms(&self) -> (f64, f64) {
        let rel = |sq: f64, norm: f64| match sq == 0.0 {
            true => 0.0,
            false => (sq / norm).sqrt(),
        };
        (
            rel(self.sq, self.norm),
            rel(self.measured_sq, self.measured_norm),
        )
    }
}

/// Moves the tap's differences onto what the chosen families' ops wrote: in each row, as many
/// elements as differed there, each by one measured difference, landing on a seeded element of
/// the same magnitude rank block. A row or an op that was bit-equal takes none. The draw follows
/// from the seed and the element's place alone, so two arms over the same graphs draw alike.
pub struct Perturb {
    pub seed: u64,
    pub families: BTreeSet<&'static str>,
    pub sizes: Rc<Sizes>,
    pub vocab: usize,
    /// Restricts the noise to this row of the prefill's first forward, the prompt's position.
    pub row: Option<usize>,
    /// What each difference is multiplied by.
    pub scale: f64,
    pub applied: BTreeMap<(Phase, &'static str), Applied>,
}

impl Probe for Perturb {
    fn before(&mut self, _: Site, _: &Graph, _: &[Vec<f32>]) {}

    fn after(&mut self, site: Site, graph: &Graph, values: &mut [Vec<f32>]) {
        if self.row.is_some() && (site.phase != Phase::Prefill || site.forward != 0) {
            return;
        }
        let op = &graph.ops[site.op];
        let Some(family) = family_of(op, self.vocab).filter(|f| self.families.contains(f)) else {
            return;
        };
        let sizes = Rc::clone(&self.sizes);
        let rows = sizes
            .get(&(site.phase, site.graph, site.forward, site.op))
            .unwrap_or_else(|| panic!("the tap measured nothing for {site:?} ({family})"));
        let id = op.io().1[0];
        let dtype = graph.desc(id).dtype;
        let width = row_width(graph, site.op + 1, id);
        let tensor = &mut values[id.0 as usize];
        assert_eq!(
            tensor.len(),
            rows.len() * width,
            "the rows of {site:?} ({family})"
        );
        let at = [
            self.seed,
            site.graph,
            u64::from(site.forward) << 32 | site.op as u64,
            u64::from(id.0),
            u64::from(site.phase == Phase::Decode),
        ]
        .iter()
        .fold(0, |h, &v| mix(h ^ v));
        let applied = self.applied.entry((site.phase, family)).or_default();
        let was = self.row.map(|_| tensor.clone());
        for (r, (row, diff)) in tensor.chunks_mut(width).zip(rows).enumerate() {
            if self.row.is_some_and(|only| only != r) {
                continue;
            }
            let at = mix(at ^ r as u64);
            applied.total += width;
            applied.measured += diff.moved.len();
            applied.measured_sq += diff.sq;
            applied.measured_norm += diff.norm;
            for &v in row.iter() {
                applied.norm += f64::from(stored_as(dtype, v)).powi(2);
            }
            if diff.moved.is_empty() {
                continue;
            }
            let order = ranked(row);
            let binades: Vec<u32> = order.iter().map(|&i| binade(dtype, row[i])).collect();
            let bucket = |rank: usize| (rank / RANK_BLOCK, binades[rank]);
            let mut rank_lo = 0;
            for of_block in diff
                .moved
                .chunk_by(|a, b| bucket(a.0 as usize) == bucket(b.0 as usize))
            {
                let key = bucket(of_block[0].0 as usize);
                while rank_lo < width && bucket(rank_lo) < key {
                    rank_lo += 1;
                }
                let mut rank_hi = rank_lo;
                while rank_hi < width && bucket(rank_hi) == key {
                    rank_hi += 1;
                }
                let mut members = order[rank_lo..rank_hi].to_vec();
                members.sort_unstable_by_key(|&i| mix(at ^ i as u64));
                for (&i, &(_, by)) in members.iter().zip(of_block) {
                    let before = stored_as(dtype, row[i]);
                    let after = moved_by(dtype, row[i], by, self.scale, mix(mix(at ^ i as u64)));
                    if after.to_bits() != before.to_bits() {
                        row[i] = after;
                        applied.changed += 1;
                        applied.sq += f64::from(after - before).powi(2);
                    }
                }
                rank_lo = rank_hi;
            }
        }
        if let (Some(only), Some(was)) = (self.row, was) {
            let outside = tensor
                .iter()
                .zip(&was)
                .enumerate()
                .filter(|(i, (a, b))| i / width != only && a.to_bits() != b.to_bits())
                .count();
            assert_eq!(
                outside, 0,
                "op {} {family}: elements outside row {only} changed",
                site.op
            );
        }
    }
}

/// The tensors each op of an emulated run's prefill wrote, and each Linear's activations.
#[derive(Default)]
pub struct Capture {
    /// By `(graph, forward, op, output)`, `output` counting the op's writes. Not by tensor id:
    /// the GPU run may have split the tapped graph's internal tensors per definition
    /// ([`Graph::ssa_split_internals`]), which the emulated run's graph is not.
    pub written: HashMap<(u64, u32, usize, usize), Vec<f32>>,
    /// By `(graph, forward, op)`.
    pub linear_x: HashMap<(u64, u32, usize), Vec<f32>>,
}

impl Capture {
    /// What the emulated run wrote where the unit of `ops` leaves `tensor` of `graph`, the
    /// tapped graph: behind the last op of the unit that writes it, which in a unit that keeps
    /// each op's outputs need not be the unit's last op.
    pub fn of_unit(&self, graph: &Graph, forward: u32, ops: &[usize], tensor: TensorId) -> &[f32] {
        let (op, output) = ops
            .iter()
            .rev()
            .find_map(|&i| {
                let writes = graph.ops[i].io().1;
                writes.iter().position(|&t| t == tensor).map(|k| (i, k))
            })
            .unwrap_or_else(|| panic!("no op of the unit {ops:?} writes tensor {}", tensor.0));
        self.written
            .get(&(graph_id(graph), forward, op, output))
            .unwrap_or_else(|| {
                panic!(
                    "the emulated run kept nothing of tensor {} from op {op} of the unit {ops:?}",
                    tensor.0
                )
            })
    }
}

impl Probe for Capture {
    fn before(&mut self, site: Site, graph: &Graph, values: &[Vec<f32>]) {
        if let (Phase::Prefill, Op::Linear { x, .. }) = (site.phase, &graph.ops[site.op]) {
            self.linear_x.insert(
                (site.graph, site.forward, site.op),
                values[x.0 as usize].clone(),
            );
        }
    }

    fn after(&mut self, site: Site, graph: &Graph, values: &mut [Vec<f32>]) {
        if site.phase != Phase::Prefill {
            return;
        }
        for (output, TensorId(id)) in graph.ops[site.op].io().1.into_iter().enumerate() {
            if let Some(v) = values.get(id as usize).filter(|v| !v.is_empty()) {
                self.written
                    .insert((site.graph, site.forward, site.op, output), v.clone());
            }
        }
    }
}

/// `report` with every int8 Linear computing on f32 activations instead, and declaring no order:
/// the same graphs with no activation quantization.
pub fn with_float_linears(report: &PrecisionReport) -> PrecisionReport {
    let mut float = report.clone();
    for p in Phase::ALL {
        let phase = float.phase_mut(p);
        let entries = phase.ops.values_mut().chain(phase.forwards.values_mut());
        for entry in entries {
            let mut changed = Vec::new();
            for (part, precision, kernel) in &mut entry.math {
                if let Precision::Linear { act, weight, acc } = precision
                    && matches!(act, Act::Int8 { .. })
                {
                    *act = Act::F32;
                    *weight = Weight::Widened;
                    *acc = infr_core::precision::Acc::F32;
                    changed.push((*part, *kernel));
                }
            }
            entry.orders.retain(|&(p, _, k)| !changed.contains(&(p, k)));
        }
    }
    float
}
