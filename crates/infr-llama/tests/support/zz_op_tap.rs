//! The comparison behind the op tap test (`gpu_op_tap.rs`): each tapped unit rebuilt as a graph
//! of its own, run on the CPU on the bytes the GPU read, and its outputs held against the bytes
//! the GPU wrote.

use infr_core::backend::{Backend, Bindings, Buffer, BufferUsage};
use infr_core::graph::{Graph, Op, TensorKind};
use infr_core::precision::{
    Act, OpEntry, Phase, Precision, PrecisionReport, Round, Rounds, classify, graph_id,
};
use infr_core::{DType, TensorDesc, TensorId};
use infr_cpu::CpuBackend;
use infr_cpu::emulation::Emulation;
use infr_llama::seam::GraphShape;
use infr_llama::tolerance::FIRST_ROWS;
use infr_vulkan::op_tap::{Tapped, TappedUnit};
use std::collections::{BTreeMap, BTreeSet, HashMap};
use std::sync::Arc;

/// An op of a phase: `(phase, graph id, op index)`.
pub type Site = (Phase, u64, u32);

/// Ops, each with the number of the forward it ran in.
pub type Sites = BTreeSet<(Site, u32)>;

/// The phases a forced run records, in the order they run.
pub const FORCED_PHASES: [Phase; 2] = [Phase::Prefill, Phase::Decode];

/// Whether `op` is a Linear over int8 activations.
fn is_int8(op: &OpEntry) -> bool {
    op.name == "Linear"
        && op.math.iter().any(|&(_, precision, _)| {
            matches!(
                precision,
                Precision::Linear {
                    act: Act::Int8 { .. },
                    ..
                }
            )
        })
}

/// Whether `op` is a Linear over int8 activations whose every kernel declared an order.
fn is_declared_int8(op: &OpEntry) -> bool {
    is_int8(op)
        && op
            .math
            .iter()
            .all(|&(part, _, kernel)| op.orders.iter().any(|&(p, _, k)| p == part && k == kernel))
}

/// The kernels of the int8 GEMM that declare no order yet.
const UNMODELLED_GEMM: &str = "native_gemm_mmq_";

/// A run's precision report and the emulation of the whole of it, which the gate's emulated run
/// is made from: a run the gate could not emulate is refused here too.
pub struct Run<'a> {
    report: &'a PrecisionReport,
    emulation: Emulation,
}

impl<'a> Run<'a> {
    pub fn new(report: &'a PrecisionReport) -> Self {
        let emulation = Emulation::from_report(report).unwrap_or_else(|e| panic!("the run: {e}"));
        Self { report, emulation }
    }

    /// The entry the emulation takes for the op at `index` of `graph` in its forward numbered
    /// `forward`; `None` for an op the report files nothing for.
    pub fn entry(&self, phase: Phase, graph: u64, index: u32, forward: u32) -> Option<&'a OpEntry> {
        let filed = self
            .emulation
            .filed_forward(phase, graph, index, forward)
            .unwrap_or_else(|| {
                panic!(
                    "no forward the run filed answers for {phase:?} op {index} of forward {forward}"
                )
            });
        let p = self.report.phase(phase);
        match filed {
            Some(f) => p.forwards.get(&(graph, index, f)),
            None => p.ops.get(&(graph, index)),
        }
    }

    /// Whether the int8 Linear at `site` of `forward` is a prefill one computed by the int8
    /// GEMM alone, which has no declared order: the one kind the op tap accepts undeclared.
    pub fn is_open_gemm(&self, (phase, graph, index): Site, forward: u32) -> bool {
        phase == Phase::Prefill
            && self.entry(phase, graph, index, forward).is_some_and(|e| {
                e.math
                    .iter()
                    .all(|&(_, _, k)| k.starts_with(UNMODELLED_GEMM))
            })
    }

    /// The int8 Linears of every forward the run ran, `(with a declared order, without one)`,
    /// each with its forward's number.
    pub fn int8_sites(&self) -> (Sites, Sites) {
        let (mut declared, mut undeclared) = (BTreeSet::new(), BTreeSet::new());
        for phase in Phase::ALL {
            let p = self.report.phase(phase);
            for (&graph, f) in &p.graph_forwards {
                for &(_, index) in p.ops.range((graph, 0)..=(graph, u32::MAX)).map(|(k, _)| k) {
                    for forward in 0..f.run {
                        let Some(entry) = self.entry(phase, graph, index, forward) else {
                            continue;
                        };
                        if !is_int8(entry) {
                            continue;
                        }
                        let into = match is_declared_int8(entry) {
                            true => &mut declared,
                            false => &mut undeclared,
                        };
                        into.insert(((phase, graph, index), forward));
                    }
                }
            }
        }
        (declared, undeclared)
    }
}

/// Panic unless the units captured every op of every forward the run ran, once each.
pub fn assert_every_op_captured(tapped: &Tapped, report: &PrecisionReport) {
    let mut captured: BTreeMap<(Phase, u64, u32), (Vec<usize>, usize)> = BTreeMap::new();
    for u in &tapped.units {
        let key = (u.phase, graph_id(&u.graph), u.forward);
        let (ops, len) = captured
            .entry(key)
            .or_insert_with(|| (Vec::new(), u.graph.ops.len()));
        assert_eq!(*len, u.graph.ops.len(), "the graph of forward {key:?}");
        ops.extend(&u.ops);
    }
    let mut ran = BTreeSet::new();
    for phase in Phase::ALL {
        for (&graph, f) in &report.phase(phase).graph_forwards {
            for forward in 0..f.run {
                let key = (phase, graph, forward);
                let (ops, len) = captured
                    .get_mut(&key)
                    .unwrap_or_else(|| panic!("nothing of forward {key:?} was captured"));
                ops.sort_unstable();
                assert_eq!(
                    *ops,
                    (0..*len).collect::<Vec<_>>(),
                    "the ops captured of forward {key:?}, against the graph's"
                );
                ran.insert(key);
            }
        }
    }
    assert!(
        captured.keys().all(|k| ran.contains(k)),
        "units of a forward the report does not count"
    );
}

/// The op family `op`'s figures are summed under.
fn op_family(op: &Op) -> &'static str {
    match op {
        Op::Linear { .. } => "Linear",
        Op::Hadamard { .. } => "Hadamard",
        Op::HadamardPerm { .. } => "HadamardPerm",
        Op::DeltaNet { .. } => "DeltaNet",
        Op::Conv1dSilu { .. } | Op::ShortConv { .. } => "convolution",
        Op::Attention { .. } => "attention",
        Op::RmsNorm { .. } | Op::QkNorm { .. } | Op::GatedRmsNorm { .. } => "norm",
        Op::GatedAct { .. }
        | Op::GatedActFused { .. }
        | Op::Gelu { .. }
        | Op::ReluSquared { .. }
        | Op::Xielu { .. }
        | Op::GaussianTopk { .. } => "activation",
        Op::Rope { .. } | Op::QkNormRope { .. } => "RoPE",
        Op::EmbedGather { .. } => "embedding",
        other => other.kind(),
    }
}

/// The recurrent state `op` reads and leaves updated, if it keeps one.
fn state_of(op: &Op) -> Option<TensorId> {
    match *op {
        Op::Conv1dSilu { state, .. }
        | Op::ShortConv { state, .. }
        | Op::DeltaNet { state, .. }
        | Op::Mamba2 { state, .. } => Some(state),
        _ => None,
    }
}

/// The captured bytes of `id` among a unit's `list`.
fn captured_of(list: &[(TensorId, Arc<Vec<u8>>)], id: TensorId) -> &Arc<Vec<u8>> {
    &list
        .iter()
        .find(|(i, _)| *i == id)
        .unwrap_or_else(|| panic!("tensor {} was not captured", id.0))
        .1
}

/// Panic unless the captured bytes hang together along the run. Within a forward, a unit reads of
/// a tensor an earlier unit wrote what that unit was captured leaving there. A recurrent state,
/// which forwards of different graphs hand on, is zeros for the run's first forward, is for each
/// later one what the forward before it left, and is changed by its op. The states are matched by
/// their op's kind and its rank among that kind in its graph, so every graph has to hold every
/// recurrent layer.
pub fn assert_captures_chain(tapped: &Tapped) {
    let mut states: BTreeMap<(&str, usize), Arc<Vec<u8>>> = BTreeMap::new();
    let mut forward = None;
    let mut written: HashMap<TensorId, &Arc<Vec<u8>>> = HashMap::new();
    for u in &tapped.units {
        let key = (u.phase, graph_id(&u.graph), u.forward);
        if forward != Some(key) {
            forward = Some(key);
            written.clear();
        }
        let at = format!("{:?} forward {} ops {:?}", u.phase, u.forward, u.ops);
        for (id, bytes) in &u.inputs {
            if let Some(&left) = written.get(id) {
                assert!(
                    left == bytes,
                    "{at}: tensor {} read other than the unit before left it",
                    id.0
                );
            }
        }
        for &i in &u.ops {
            let op = &u.graph.ops[i];
            let Some(state) = state_of(op) else {
                continue;
            };
            let nth = u.graph.ops[..i]
                .iter()
                .filter(|o| o.kind() == op.kind())
                .count();
            let before = captured_of(&u.inputs, state);
            let after = captured_of(&u.outputs, state);
            match states.insert((op.kind(), nth), after.clone()) {
                Some(left) => assert!(
                    left == *before,
                    "{at}: state read other than the forward before left it"
                ),
                None => assert!(
                    before.iter().all(|&b| b == 0),
                    "{at}: the run's first state read is not zeros"
                ),
            }
            assert!(before != after, "{at}: the op left its state unchanged");
        }
        written.extend(u.outputs.iter().map(|(id, bytes)| (*id, bytes)));
    }
}

/// `unit` with the `x` and `dst` of each of its `Linear`s and `Hadamard`s, and the `dst` of each
/// of its `CopyStrided`s, cut to the prefix the op uses: a scratch tensor is as wide as its
/// widest user, and the bytes past that prefix are another op's. No other op's tensors are cut.
fn trimmed(unit: &TappedUnit) -> TappedUnit {
    let mut extent: HashMap<TensorId, usize> = HashMap::new();
    for &i in &unit.ops {
        let spans = match unit.graph.ops[i] {
            Op::Linear {
                x,
                dst,
                m,
                in_f,
                out_f,
                ..
            } => vec![(x, m, in_f), (dst, m, out_f)],
            Op::Hadamard {
                x, dst, rows, n, ..
            } => vec![(x, rows, n), (dst, rows, n)],
            Op::HadamardPerm {
                x, dst, rows, n, ..
            } => vec![(x, rows, n), (dst, rows, n)],
            Op::CopyStrided {
                dst,
                dst_stride,
                rows,
                ..
            } => vec![(dst, rows, dst_stride)],
            // The sliding-window layers' narrower heads in the full layers' wider scratch.
            Op::QkNorm { dst, rows, n_head, head_dim, .. }
            | Op::QkNormRope { dst, rows, n_head, head_dim, .. } => vec![(dst, rows, n_head * head_dim)],
            Op::Attention { q, dst, rows, n_head, head_dim, .. } => {
                vec![(q, rows, n_head * head_dim), (dst, rows, n_head * head_dim)]
            }
            _ => Vec::new(),
        };
        for (id, rows, width) in spans {
            let e = extent.entry(id).or_default();
            *e = (*e).max(rows as usize * width as usize);
        }
    }
    let mut graph = (*unit.graph).clone();
    for (&id, &n) in &extent {
        let decl = &mut graph.tensors[id.0 as usize];
        if decl.kind != TensorKind::Weight && n < decl.desc.numel() {
            decl.desc = TensorDesc::new(vec![n], decl.desc.dtype);
        }
    }
    let cut = |list: &[(TensorId, Arc<Vec<u8>>)]| -> Vec<(TensorId, Arc<Vec<u8>>)> {
        list.iter()
            .map(|(id, bytes)| {
                let desc = graph.desc(*id);
                match desc.dtype.dense_bytes(desc.numel()) {
                    Some(len) if extent.contains_key(id) && len < bytes.len() => {
                        (*id, Arc::new(bytes[..len].to_vec()))
                    }
                    _ => (*id, bytes.clone()),
                }
            })
            .collect()
    };
    let (inputs, outputs) = (cut(&unit.inputs), cut(&unit.outputs));
    TappedUnit {
        graph: Arc::new(graph),
        inputs,
        outputs,
        ..unit.clone()
    }
}

/// The int8 quantizer's block, in elements.
const BLOCK: usize = 32;

/// The larger of two figures, a NaN being the largest.
fn larger(a: f64, b: f64) -> f64 {
    match b.total_cmp(&a).is_gt() {
        true => b,
        false => a,
    }
}

/// The RMS of a difference over the RMS of the GPU's output, from their sums of squares.
fn rel(sq: f64, norm: f64) -> f64 {
    match sq == 0.0 {
        true => 0.0,
        false => (sq / norm).sqrt().abs(),
    }
}

/// How one output of a unit compares with the GPU's.
#[derive(Clone, Copy, Debug, Default)]
pub struct Diff {
    pub equal: usize,
    pub total: usize,
    pub max_abs: f64,
    /// The relative RMS difference over the whole tensor.
    pub rel_rms: f64,
    /// The sums of squares [`Self::rel_rms`] is made of: the difference's and the GPU's.
    pub sq: f64,
    pub norm: f64,
    /// Of an f16 output, the elements the GPU holds one f16 value below the other side's, one
    /// above, and further off either way.
    pub steps: [usize; 3],
    /// The worst row's relative RMS difference, against that row's RMS.
    pub row: f64,
    /// The worst 32-element block's, against that block's RMS.
    pub block: f64,
    /// The row that block is in: of a state, a history slot or a value head.
    pub block_row: usize,
    /// Each of the first [`FIRST_ROWS`] rows' own, `(row, worst block)`; `None` for a row the
    /// tensor does not have or none of whose elements is counted.
    pub first: [Option<(f64, f64)>; FIRST_ROWS],
}

impl Diff {
    pub fn bit_equal(&self) -> bool {
        self.total > 0 && self.equal == self.total
    }

    /// The counts of both, and the worse of each figure.
    fn merge(self, o: Self) -> Self {
        let mut first = self.first;
        for (a, b) in first.iter_mut().zip(o.first) {
            *a = match (*a, b) {
                (Some(a), Some(b)) => Some((larger(a.0, b.0), larger(a.1, b.1))),
                (a, b) => a.or(b),
            };
        }
        Self {
            equal: self.equal + o.equal,
            total: self.total + o.total,
            max_abs: larger(self.max_abs, o.max_abs),
            rel_rms: larger(self.rel_rms, o.rel_rms),
            row: larger(self.row, o.row),
            block: larger(self.block, o.block),
            block_row: match o.block.total_cmp(&self.block).is_gt() {
                true => o.block_row,
                false => self.block_row,
            },
            sq: self.sq + o.sq,
            norm: self.norm + o.norm,
            steps: std::array::from_fn(|i| self.steps[i] + o.steps[i]),
            first,
        }
    }

    pub fn figures(&self) -> String {
        let at = match self.block != 0.0 {
            true => format!(" in row {}", self.block_row),
            false => String::new(),
        };
        format!(
            "{}/{} equal, max {:.3e}, rel rms {:.3e}, row {:.3e}, block {:.3e}{at}",
            self.equal, self.total, self.max_abs, self.rel_rms, self.row, self.block
        )
    }
}

/// One tapped unit, compared.
pub struct Row {
    pub phase: Phase,
    /// The forward's number among its graph's in its phase.
    pub forward: u32,
    /// The unit's int8 Linears with a declared order: of a fused `Linear` and `Add`, the
    /// Linear alone.
    pub int8: Vec<Site>,
    /// The unit's ops and kernels, without its shapes.
    pub kind: String,
    /// The op family of the unit's first op.
    pub family: &'static str,
    /// The outputs that are not a recurrent state, against the emulation and the f32 reference.
    pub emulated: Diff,
    pub plain: Diff,
    /// The recurrent state the unit left, against the two. Its rows are a state's (history slots,
    /// value heads), not tokens. The flag is [`Row::f32_here`]'s, of the state.
    pub state: Option<(Diff, Diff, bool)>,
    /// Every emulated output that is not a state is byte-equal to its f32 output: an observation
    /// of this unit's inputs, whatever the run filed for its ops.
    pub f32_here: bool,
    pub line: String,
    /// Each output's comparison with the emulation, and the emulation's bytes for it; the
    /// amplification test reads them, the op tap test does not.
    #[allow(
        dead_code,
        reason = "read by gpu_int8_amplification, unused by gpu_op_tap"
    )]
    pub outputs: Vec<(Diff, Vec<u8>)>,
}

impl Row {
    /// The worst block over the outputs and the state, against the emulation and the f32
    /// reference.
    fn worst_block(&self) -> (f64, f64) {
        let (e, p, _) = self.state.unwrap_or_default();
        (
            larger(self.emulated.block, e.block),
            larger(self.plain.block, p.block),
        )
    }

    fn bit_equal(&self) -> bool {
        self.emulated.bit_equal() && self.state.is_none_or(|(e, ..)| e.bit_equal())
    }
}

/// The values of `bytes`, a tensor of `dtype`, and the bytes of one element.
pub fn values(dtype: DType, bytes: &[u8]) -> (Vec<f64>, usize) {
    let size = dtype.dense_bytes(1).expect("a dense tensor");
    let value = |b: &[u8]| match dtype {
        DType::F32 => f64::from(f32::from_le_bytes([b[0], b[1], b[2], b[3]])),
        DType::I32 => f64::from(i32::from_le_bytes([b[0], b[1], b[2], b[3]])),
        DType::F16 => f64::from(half::f16::from_le_bytes([b[0], b[1]])),
        other => panic!("the tap comparison reads no {other:?}"),
    };
    (bytes.chunks_exact(size).map(value).collect(), size)
}

/// `cpu` against `gpu`, both of `dtype` in rows of `width`, over the elements `counted` keeps.
pub fn diff(dtype: DType, width: usize, gpu: &[u8], cpu: &[u8], counted: &[bool]) -> Diff {
    assert_eq!(gpu.len(), cpu.len(), "the two outputs' sizes");
    let (g, size) = values(dtype, gpu);
    let (c, _) = values(dtype, cpu);
    let mut d = Diff::default();
    let (mut sq, mut norm) = (0.0f64, 0.0f64);
    for (r, row) in counted.chunks(width).enumerate() {
        let (mut row_sq, mut row_norm, mut row_block, mut kept) = (0.0f64, 0.0f64, 0.0f64, 0);
        for (b, block) in row.chunks(BLOCK).enumerate() {
            let (mut block_sq, mut block_norm) = (0.0f64, 0.0f64);
            for (j, _) in block.iter().enumerate().filter(|&(_, &keep)| keep) {
                let i = r * width + b * BLOCK + j;
                kept += 1;
                d.equal +=
                    usize::from(gpu[i * size..(i + 1) * size] == cpu[i * size..(i + 1) * size]);
                if dtype == DType::F16 {
                    let at = |b: &[u8]| {
                        f16_index(half::f16::from_le_bytes([b[i * size], b[i * size + 1]]))
                    };
                    match at(gpu) - at(cpu) {
                        0 => {}
                        -1 => d.steps[0] += 1,
                        1 => d.steps[1] += 1,
                        _ => d.steps[2] += 1,
                    }
                }
                let e = (g[i] - c[i]).abs();
                d.max_abs = larger(d.max_abs, e);
                block_sq += e * e;
                block_norm += g[i] * g[i];
            }
            row_block = larger(row_block, rel(block_sq, block_norm));
            row_sq += block_sq;
            row_norm += block_norm;
        }
        d.total += kept;
        sq += row_sq;
        norm += row_norm;
        if kept > 0 {
            let row_rel = rel(row_sq, row_norm);
            d.row = larger(d.row, row_rel);
            if row_block.total_cmp(&d.block).is_gt() {
                (d.block, d.block_row) = (row_block, r);
            }
            if r < FIRST_ROWS {
                d.first[r] = Some((row_rel, row_block));
            }
        }
    }
    d.rel_rms = rel(sq, norm);
    (d.sq, d.norm) = (sq, norm);
    d
}

/// `x`'s place in the order of the f16 values, the two zeros sharing one.
pub fn f16_index(x: half::f16) -> i32 {
    let magnitude = i32::from(x.to_bits() & 0x7fff);
    match x.is_sign_negative() {
        true => -magnitude,
        false => magnitude,
    }
}

/// The elements of one row of `tensor`, from the last op of `graph` ahead of `end` that writes
/// it: the graph's tensors are flat, so their shapes do not say. A KV store's row is its
/// cache's, and a residual add's is its operand's.
pub fn row_width(graph: &Graph, end: usize, tensor: TensorId) -> usize {
    let width = graph.ops[..end]
        .iter()
        .enumerate()
        .rev()
        .find(|(_, op)| op.io().1.contains(&tensor))
        .map(|(i, op)| match *op {
            Op::Linear { out_f, .. } => out_f,
            Op::Hadamard { n, .. } => n,
            Op::HadamardPerm { n, .. } => n,
            Op::CopyStrided { dst_stride, .. } => dst_stride,
            Op::Conv1dSilu { channels, .. } | Op::ShortConv { channels, .. } => channels,
            Op::Mamba2 {
                state,
                head_dim,
                d_state,
                ..
            } if state == tensor => head_dim * d_state,
            Op::Mamba2 {
                n_head, head_dim, ..
            } => n_head * head_dim,
            // A state row is one value head's `head_k x head_v` matrix.
            Op::DeltaNet {
                state,
                head_k,
                head_v,
                ..
            } if state == tensor => head_k * head_v,
            Op::DeltaNet {
                n_vhead, head_v, ..
            } => n_vhead * head_v,
            Op::GatedAct { nff, .. } => nff,
            Op::Gelu { n, .. } | Op::ReluSquared { n, .. } | Op::Xielu { n, .. } => n,
            Op::GaussianTopk { dim, .. } | Op::MatchMagnitude { dim, .. } => dim,
            Op::AltupPredict {
                n_altup, n_embd, ..
            } => n_altup * n_embd,
            Op::RmsNorm { dim, .. } => dim,
            Op::Add { a, .. } => row_width(graph, i, a) as u32,
            Op::GatedActFused { nff, .. } => nff,
            Op::EmbedGather { ne, .. } => ne,
            Op::Rope {
                n_head, head_dim, ..
            }
            | Op::QkNormRope {
                n_head, head_dim, ..
            }
            | Op::QkNorm {
                n_head, head_dim, ..
            }
            | Op::GatedRmsNorm {
                n_head, head_dim, ..
            }
            | Op::Attention {
                n_head, head_dim, ..
            } => n_head * head_dim,
            Op::WriteKv { row_stride, .. } => row_stride,
            Op::Argmax { .. } => 1,
            _ => { let n = graph.desc(tensor).numel(); if n % 2816 == 0 { 2816 } else if n % 128 == 0 { 128 } else { n as u32 } }
        });
    width.expect("a tensor some op writes") as usize
}

/// Give `graph`'s cache ops the position a replayed tape read from its params, `pos`, in place of
/// the one the graph was built with: the row a KV store writes, and the rows an attention reads.
fn at_position(graph: &mut Graph, pos: u32) {
    let rows: Vec<Option<u32>> = graph
        .ops
        .iter()
        .map(|op| match *op {
            Op::Attention {
                k_cache,
                n_kv,
                head_dim,
                ..
            } => Some(graph.desc(k_cache).numel() as u32 / (n_kv * head_dim)),
            _ => None,
        })
        .collect();
    for (op, rows) in graph.ops.iter_mut().zip(rows) {
        match op {
            Op::WriteKv { pos: p, .. } => *p = pos,
            Op::Attention { pos: p, kv_len, .. } => {
                *p = pos;
                *kv_len = (pos + 1).min(rows.expect("an attention's cache rows"));
            }
            _ => {}
        }
    }
}

/// The graph holding only `unit`'s ops: what they read bound as inputs or weights, what they
/// write read back, every other tensor left unmaterialized.
fn unit_graph(unit: &TappedUnit) -> Graph {
    let mut g = (*unit.graph).clone();
    g.ops = unit
        .ops
        .iter()
        .map(|&i| unit.graph.ops[i].clone())
        .collect();
    g.replay_only = false;
    if let Some(pos) = unit.live_pos {
        // A RoPE takes its position from the `positions` tensor, the cache ops from the
        // replay's params: the two have to be one.
        for &i in &unit.ops {
            if let Op::Rope { positions, .. } | Op::QkNormRope { positions, .. } = unit.graph.ops[i]
            {
                let (_, bytes) = unit
                    .inputs
                    .iter()
                    .find(|(id, _)| *id == positions)
                    .expect("a RoPE reads its positions");
                assert_eq!(bytes[..4], (pos as i32).to_le_bytes(), "positions[0]");
            }
        }
        at_position(&mut g, pos);
    }
    let inputs: BTreeSet<u32> = unit.inputs.iter().map(|(id, _)| id.0).collect();
    let outputs: BTreeSet<u32> = unit.outputs.iter().map(|(id, _)| id.0).collect();
    let in_place = g.in_place_inputs().clone();
    let within: BTreeSet<u32> = g
        .ops
        .iter()
        .flat_map(|op| op.io().1)
        .map(|id| id.0)
        .filter(|id| !outputs.contains(id) && !inputs.contains(id))
        .collect();
    for (i, decl) in g.tensors.iter_mut().enumerate() {
        let id = i as u32;
        if decl.kind == TensorKind::Weight {
            continue;
        }
        decl.kind = if within.contains(&id) {
            TensorKind::Internal
        } else if outputs.contains(&id) && !in_place.contains(&TensorId(id)) {
            // A tensor both read and written in place is loaded and written back as an f32
            // input; no other dtype is.
            if inputs.contains(&id) {
                assert_eq!(decl.desc.dtype, DType::F32, "an in-place tensor {id}");
                TensorKind::Input
            } else {
                // The CPU computes in f32 and writes an output back as f32, so it is read as
                // f32 and rounded to the GPU's storage type afterwards (`stored`).
                decl.desc.dtype = DType::F32;
                TensorKind::Output
            }
        } else {
            TensorKind::Input
        };
    }
    g.inputs.clear();
    g.outputs = unit.outputs.iter().map(|&(id, _)| id).collect();
    g
}

/// The emulation of `unit` alone, from the entries the run's emulation takes for its forward,
/// filed under the unit graph's id.
fn unit_emulation(unit: &TappedUnit, graph: &Graph, run: &Run) -> Emulation {
    let whole = graph_id(&unit.graph);
    let id = graph_id(graph);
    let mut alone = PrecisionReport::default();
    let to = alone.phase_mut(unit.phase);
    for (k, &i) in unit.ops.iter().enumerate() {
        match run.entry(unit.phase, whole, i as u32, unit.forward) {
            Some(entry) => {
                to.ops.insert((id, k as u32), entry.clone());
            }
            None => assert!(
                classify(&unit.graph, &unit.graph.ops[i]).is_none(),
                "the run filed nothing for {:?} op {i}",
                unit.phase
            ),
        }
    }
    Emulation::from_report(&alone).unwrap_or_else(|e| panic!("op {:?}: {e}", unit.ops))
}

/// Panic unless every later op of `unit`'s graph that reads `tensor`, which the GPU stored as
/// f16 and the CPU computed in f32, declared that it reads it rounded to f16: that declaration
/// is what rounds it in an emulated run, and [`stored`] rounds it here.
fn assert_read_as_f16(unit: &TappedUnit, tensor: TensorId, run: &Run) {
    let graph = &unit.graph;
    let id = graph_id(graph);
    let last = *unit.ops.last().expect("a unit has an op");
    let mut readers = 0;
    for (j, op) in graph.ops.iter().enumerate().skip(last + 1) {
        let (reads, writes) = op.io();
        if reads.contains(&tensor) {
            let entry = run
                .entry(unit.phase, id, j as u32, unit.forward)
                .unwrap_or_else(|| panic!("op {j} reads an f16 tensor and filed nothing"));
            let rounds = match *op {
                Op::Attention { q, .. } if q == tensor => {
                    !entry.math.is_empty()
                        && entry.math.iter().all(|&(_, p, _)| {
                            matches!(p, Precision::Attention { q: Round::F16, .. })
                        })
                }
                Op::WriteKv { src, .. } if src == tensor => entry.rounds.iter().any(|&(r, _)| {
                    matches!(
                        r,
                        Rounds::Kv {
                            src: Round::F16,
                            ..
                        }
                    )
                }),
                _ => false,
            };
            assert!(
                rounds,
                "op {j} ({}) reads op {last}'s f16 output without declaring it f16: {entry:?}",
                op.kind()
            );
            readers += 1;
        }
        if writes.contains(&tensor) {
            break;
        }
    }
    assert!(readers > 0, "no op reads op {last}'s f16 output");
}

/// `f32s`, the CPU's f32 output, in the storage type `dtype` of the GPU's.
pub fn stored(dtype: DType, f32s: &[u8]) -> Vec<u8> {
    let (v, _) = values(DType::F32, f32s);
    match dtype {
        DType::F32 => f32s.to_vec(),
        DType::F16 => v
            .iter()
            .flat_map(|&x| half::f16::from_f32(x as f32).to_le_bytes())
            .collect(),
        DType::I32 => v.iter().flat_map(|&x| (x as i32).to_le_bytes()).collect(),
        other => panic!("the tap comparison stores no {other:?}"),
    }
}

/// `graph`, `unit`'s own, run on `be` over the bytes the GPU read: each output's bytes, in the
/// GPU's storage types.
fn run(be: &CpuBackend, unit: &TappedUnit, graph: &Graph) -> Vec<Vec<u8>> {
    be.op_phase(unit.phase);
    let mut buffers: HashMap<u32, Box<dyn Buffer>> = HashMap::new();
    let alloc = |len: usize, bytes: Option<&[u8]>| {
        let b = be.alloc(len, BufferUsage::Activations).expect("alloc");
        if let Some(bytes) = bytes {
            be.upload(b.as_ref(), bytes).expect("upload");
        }
        b
    };
    for (id, bytes) in &unit.inputs {
        buffers.insert(id.0, alloc(bytes.len(), Some(bytes)));
    }
    // An output not also read is written back as f32.
    let widened = |id: TensorId| {
        graph.desc(id).dtype == DType::F32 && unit.graph.desc(id).dtype != DType::F32
    };
    for (id, bytes) in &unit.outputs {
        let elements = bytes.len() / values(unit.graph.desc(*id).dtype, bytes).1;
        let len = if widened(*id) {
            elements * 4
        } else {
            bytes.len()
        };
        buffers.entry(id.0).or_insert_with(|| alloc(len, None));
    }
    let mut bindings = Bindings::new();
    for (&id, b) in &buffers {
        bindings.bind(TensorId(id), b.as_ref());
    }
    let plan = be.compile(graph).expect("compile");
    be.execute(plan.as_ref(), &bindings)
        .unwrap_or_else(|e| panic!("op {:?}: {e}", unit.ops));
    unit.outputs
        .iter()
        .map(|(id, gpu)| {
            let dtype = unit.graph.desc(*id).dtype;
            let len = match widened(*id) {
                true => gpu.len() / values(dtype, gpu).1 * 4,
                false => gpu.len(),
            };
            let mut out = vec![0u8; len];
            be.download(buffers[&id.0].as_ref(), &mut out)
                .expect("download");
            match widened(*id) {
                true => stored(dtype, &out),
                false => out,
            }
        })
        .collect()
}

/// The layer of op `index`, counted by the residual adds ahead of it, two a layer.
pub fn layer(graph: &Graph, index: usize) -> usize {
    graph.ops[..index]
        .iter()
        .filter(|op| matches!(op, Op::Add { .. } | Op::RmsNormAdd { .. }))
        .count()
        / 2
}

/// The kernels the report counted under op `index` of `graph`.
fn kernels(report: &PrecisionReport, phase: Phase, graph: u64, index: usize) -> Vec<&'static str> {
    let p = report.phase(phase);
    let set: BTreeSet<&'static str> = p
        .dispatched
        .keys()
        .chain(p.unclassified.keys())
        .filter(|s| s.graph == graph && s.index as usize == index)
        .map(|s| s.kernel)
        .collect();
    set.into_iter().collect()
}

/// Every tapped unit compared, in execution order.
pub fn compare(tapped: &Tapped, run_: &Run, shape: GraphShape) -> Vec<Row> {
    let cfg = Arc::new(infr_core::config::Config::default());
    let plain = CpuBackend::reference_with(cfg.clone());
    tapped
        .units
        .iter()
        .map(|unit| {
            let unit = &trimmed(unit);
            let graph = unit_graph(unit);
            let emulating = CpuBackend::reference_emulating(
                cfg.clone(),
                Arc::new(unit_emulation(unit, &graph, run_)),
                shape.combined_gu,
                shape.gated_rmsnorm,
            );
            let emulated = run(&emulating, unit, &graph);
            let f32s = run(&plain, unit, &graph);
            let id = graph_id(&unit.graph);
            let in_place = unit.graph.in_place_inputs();
            let (mut to_emulated, mut to_plain) = (Diff::default(), Diff::default());
            let mut state: Option<(Diff, Diff, bool)> = None;
            let mut f32_here = true;
            let states: Vec<TensorId> = unit
                .ops
                .iter()
                .filter_map(|&i| state_of(&unit.graph.ops[i]))
                .collect();
            let mut shapes = Vec::new();
            let mut outputs = Vec::new();
            for (k, (tensor, gpu)) in unit.outputs.iter().enumerate() {
                let dtype = unit.graph.desc(*tensor).dtype;
                if graph.desc(*tensor).dtype != dtype {
                    assert_read_as_f16(unit, *tensor, run_);
                }
                let (_, size) = values(dtype, gpu);
                let end = unit.ops.last().expect("a unit has an op") + 1;
                let width = row_width(&unit.graph, end, *tensor);
                assert_eq!(
                    gpu.len() / size % width,
                    0,
                    "whole rows of op {:?}",
                    unit.ops
                );
                shapes.push(format!("{}x{width}", gpu.len() / size / width));
                // A strided copy counts what it writes, and a cache written in place the
                // elements some run changed, not the rest of its capacity.
                let strided = unit.ops.iter().find_map(|&i| match unit.graph.ops[i] {
                    Op::CopyStrided {
                        dst,
                        dst_off,
                        dst_stride,
                        rows,
                        n,
                        ..
                    } if dst == *tensor => Some([dst_off, dst_stride, rows, n].map(|v| v as usize)),
                    _ => None,
                });
                let before = unit.inputs.iter().find(|(i, _)| i == tensor);
                let counted: Vec<bool> = (0..gpu.len() / size)
                    .map(|i| match (strided, before) {
                        (Some([off, stride, rows, n]), _) => i
                            .checked_sub(off)
                            .is_some_and(|i| i / stride < rows && i % stride < n),
                        (None, Some((_, was))) if in_place.contains(tensor) => {
                            let r = i * size..(i + 1) * size;
                            [gpu.as_slice(), &emulated[k], &f32s[k]]
                                .iter()
                                .any(|b| b[r.clone()] != was[r.clone()])
                        }
                        _ => true,
                    })
                    .collect();
                let e = diff(dtype, width, gpu, &emulated[k], &counted);
                outputs.push((e, emulated[k].clone()));
                let p = diff(dtype, width, gpu, &f32s[k], &counted);
                let same = emulated[k] == f32s[k];
                if states.contains(tensor) {
                    let (se, sp, all) =
                        state.unwrap_or_else(|| (Diff::default(), Diff::default(), true));
                    state = Some((se.merge(e), sp.merge(p), all && same));
                } else {
                    f32_here &= same;
                    to_emulated = to_emulated.merge(e);
                    to_plain = to_plain.merge(p);
                }
            }
            let first = unit.ops[0];
            let name = |shaped: bool| {
                unit.ops
                    .iter()
                    .map(|&i| match unit.graph.ops[i] {
                        Op::Linear { m, in_f, out_f, .. } if shaped => {
                            format!("Linear {m}x{in_f}->{out_f}")
                        }
                        ref op => op.kind().to_string(),
                    })
                    .collect::<Vec<_>>()
                    .join(" + ")
            };
            let mut used: Vec<&str> = Vec::new();
            for &i in &unit.ops {
                used.extend(kernels(run_.report, unit.phase, id, i));
            }
            let int8: Vec<Site> = unit
                .ops
                .iter()
                .map(|&i| (unit.phase, id, i as u32))
                .filter(|s| {
                    run_.entry(s.0, s.1, s.2, unit.forward)
                        .is_some_and(is_declared_int8)
                })
                .collect();
            let line = format!(
                "{:?}{} L{} op{first} {} [{}] {}: emulation{} {}; f32 {}{}{}",
                unit.phase,
                unit.live_pos.map_or(String::new(), |p| format!(" pos {p}")),
                layer(&unit.graph, first),
                name(true),
                used.join(","),
                shapes.join(","),
                mark(usize::from(f32_here), 1),
                to_emulated.figures(),
                to_plain.figures(),
                state.map_or(String::new(), |(e, p, same)| format!(
                    "; state: emulation{} {}; f32 {}",
                    mark(usize::from(same), 1),
                    e.figures(),
                    p.figures()
                )),
                if int8.is_empty() { "" } else { " (int8 order)" },
            );
            Row {
                phase: unit.phase,
                forward: unit.forward,
                int8,
                kind: format!("{} [{}]", name(false), used.join(",")),
                family: op_family(&unit.graph.ops[first]),
                emulated: to_emulated,
                plain: to_plain,
                state,
                f32_here,
                line,
                outputs,
            }
        })
        .collect()
}

/// The mark of a name of which `same` units, of `units`, had an emulation byte-equal to the f32
/// reference.
fn mark(same: usize, units: usize) -> &'static str {
    match same {
        0 => "",
        n if n == units => " (emulation = f32 here)",
        _ => " (in part emulation = f32 here)",
    }
}

/// `tables`, the worst figures by name, ranked by the worst block of row `row`: against the
/// emulation, then against the f32 reference, a name that did not write the row last.
pub fn rank_by_row(tables: &mut [(String, Diff, Diff)], row: usize) {
    let block = |d: &Diff| d.first[row].map_or(-1.0, |(_, block)| block);
    tables.sort_by(|a, b| {
        block(&b.1)
            .total_cmp(&block(&a.1))
            .then(block(&b.2).total_cmp(&block(&a.2)))
    });
}

/// The table in execution order (the prefill, and the first decode step); per phase, over every
/// tapped forward, the `ranked` units with the worst 32-element block against the emulation, the
/// worst unit of each op family, and the worst figures of each op family and of each kind of
/// unit, ranked by the worst block; and for each of the first [`FIRST_ROWS`] rows of the
/// prefill's first forward, each kind of unit's worst figures, ranked by that row's worst block.
pub fn print(rows: &[Row], ranked: usize) {
    println!("=== the prefill and the first decode step, in execution order");
    for r in rows.iter().filter(|r| r.forward == 0) {
        println!("{}", r.line);
    }
    for phase in Phase::ALL {
        let mut of: Vec<&Row> = rows.iter().filter(|r| r.phase == phase).collect();
        if of.is_empty() {
            continue;
        }
        let int8 = of.iter().filter(|r| !r.int8.is_empty()).count();
        let off = of
            .iter()
            .filter(|r| !r.int8.is_empty() && !r.emulated.bit_equal())
            .count();
        let exact = of.iter().filter(|r| r.bit_equal()).count();
        println!(
            "=== {phase:?}: {} units, {exact} bit-equal to the emulation; {int8} int8 Linears \
             with a declared order, {off} of them not bit-equal; top {ranked} by worst block",
            of.len()
        );
        of.sort_by(|a, b| {
            let (a, b) = (a.worst_block(), b.worst_block());
            b.0.total_cmp(&a.0).then(b.1.total_cmp(&a.1))
        });
        for r in of.iter().take(ranked) {
            println!("{}", r.line);
        }
        // `of` is ranked, so a family's first unit is its worst.
        println!("=== {phase:?}: the worst unit of each op family");
        let mut listed = BTreeSet::new();
        for r in of.iter().filter(|r| listed.insert(r.family)) {
            println!("{}: {}", r.family, r.line);
        }
        for (title, worst) in [
            ("op family", worst_by(&of, |r| r.family, true)),
            ("kind of unit", worst_by(&of, |r| &r.kind, true)),
        ] {
            // Each one's worst whole-tensor, row and block figures.
            println!("=== {phase:?}: worst figures by {title}, by worst block");
            for (name, e, p) in worst {
                println!(
                    "{name}: emulation rel rms {:.3e}, row {:.3e}, block {:.3e}; f32 rel rms \
                     {:.3e}, row {:.3e}, block {:.3e}",
                    e.rel_rms, e.row, e.block, p.rel_rms, p.row, p.block
                );
            }
        }
    }
    let prefill: Vec<&Row> = rows
        .iter()
        .filter(|r| r.phase == Phase::Prefill && r.forward == 0)
        .collect();
    for row in 0..FIRST_ROWS {
        println!("=== Prefill row {row}: worst (row, block) by kind of unit");
        let show = |d: Option<(f64, f64)>| {
            d.map_or_else(
                || "not written".to_string(),
                |(r, b)| format!("row {r:.3e}, block {b:.3e}"),
            )
        };
        // A state's rows are not tokens, so no state is listed here.
        let mut kinds = worst_by(&prefill, |r| &r.kind, false);
        rank_by_row(&mut kinds, row);
        for (name, e, p) in kinds {
            println!(
                "{name}: emulation {}; f32 {}",
                show(e.first[row]),
                show(p.first[row])
            );
        }
    }
}

/// The worst of the figures of the outputs of `rows` under each `key`, and, under `states`, of
/// their states, listed apart: ranked by the worst block against the emulation, then against the
/// f32 reference. A name of whose units, all or some, the emulation was byte-equal to the f32
/// reference says so ([`mark`]).
pub fn worst_by<'a>(
    rows: &[&'a Row],
    key: impl Fn(&'a Row) -> &'a str,
    states: bool,
) -> Vec<(String, Diff, Diff)> {
    // The figures, and of how many units under the name the emulation was the f32 output, of how
    // many.
    let mut of: BTreeMap<String, (Diff, Diff, usize, usize)> = BTreeMap::new();
    for &r in rows {
        let state = r.state.filter(|_| states);
        for (name, figures) in [
            (key(r).to_string(), Some((r.emulated, r.plain, r.f32_here))),
            (format!("{} state", key(r)), state),
        ] {
            if let Some((emulated, plain, same)) = figures {
                let (e, p, here, units) = of.entry(name).or_default();
                *e = e.merge(emulated);
                *p = p.merge(plain);
                *here += usize::from(same);
                *units += 1;
            }
        }
    }
    let mut worst: Vec<(String, Diff, Diff)> = of
        .into_iter()
        .map(|(name, (e, p, here, units))| (format!("{name}{}", mark(here, units)), e, p))
        .collect();
    worst.sort_by(|a, b| {
        b.1.block
            .total_cmp(&a.1.block)
            .then(b.2.block.total_cmp(&a.2.block))
    });
    worst
}
