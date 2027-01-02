//! The recording side of the precision report ([`infr_core::precision`]): the precision each
//! dispatch computed in, and what each dispatch rounded into the buffers it wrote.
//!
//! The adapter opens an op before lowering it ([`PrecisionLog::begin_op`]), giving the op's index
//! in its graph, its role and the KV formats it touches, and names the part of a routed-expert
//! FFN it is lowering ([`crate::recorder::Recorder::op_part`]). Every recorder dispatch is
//! marked as its kernel is chosen: one doing matrix or attention arithmetic with the
//! [`Precision`] it computes in ([`crate::recorder::Recorder::math`]), one that does none but
//! rounds what it writes with that rounding ([`crate::recorder::Recorder::rounds`], or
//! [`crate::recorder::Recorder::rounds_tail`] where it writes several buffers: an activation
//! quantize, an f16 store, a KV store or dequantize, the f16 probabilities), any other as neutral
//! ([`crate::recorder::Recorder::neutral`]: a split-K reduce, a softmax combine, a router's
//! top-k). The recorder's dispatch chokepoint then files each dispatch of the open op under the
//! phase the runner last marked. A dispatch of a Linear or attention op that carried no mark is
//! kept as [`Untagged`], as is such an op none of whose dispatches carried a precision, so a
//! kernel added without its mark shows, also beside tagged ones.
//!
//! Each tag is filed with the forward it ran in: the backend opens a forward per execute
//! ([`PrecisionLog::begin_forward`]), recorded or replayed, and numbers it by the forwards of the
//! same graph and phase before it ([`PrecisionLog::forwards_ran`]), so a report can tell a short
//! last prefill chunk's kernels from the chunks' before it.
//!
//! The chokepoint also sees the buffers each dispatch binds. The log remembers, per buffer, the
//! rounding the last dispatch to write it declared for it (a dispatch with several outputs names
//! the ones it rounds, [`Outputs`]), and holds every dispatch of arithmetic to what wrote its
//! inputs ([`Precision::accepts`], [`Precision::needs`]): an int8 GEMM declared
//! with one quantizer that reads codes another one wrote, or that reads no quantizer's codes at
//! all, is kept as [`Inconsistent`]. A buffer is matched by its handle and the offset it is bound
//! at, which every quantizer and its GEMMs share.
//!
//! Every dispatch under an open op is also counted by site, the ops `classify` does not name
//! (norms, activations, RoPE, the residual adds) included, which are filed nowhere else
//! ([`infr_core::precision::PhaseMath::unclassified`]). A dispatch under no op of a phase (the
//! decode replay's position advance and sampled-id log) is counted too
//! ([`PrecisionReport::unplaced`]): nothing recorded while the log is on goes unlisted.
//!
//! Off unless a caller asks for it ([`crate::VulkanBackend::record_precision`]): a recorder then
//! reads one bool per dispatch and the adapter one atomic per op.

use crate::caps::DeviceArch;
use crate::recorder::FLASH_KV_TILE;
use crate::tuning::{DeviceFacts, arch_name, driver_name};
use ash::vk;
use infr_core::DType;
use infr_core::emulate::order::{Form, HalfFused, Int8Order, ReduceOrder, Term};
use infr_core::graph::{Graph, Op};
use infr_core::precision::{
    Acc, Act, DispatchSite, DispatchTag, GraphForwards, Inconsistent, Int8Block, Int8Quant,
    Int8Variant, KvRead, MinSum, OpRole, Part, Phase, Precision, PrecisionReport, QRound, Round,
    Rounds, ScaleType, UnplacedSite, Untagged, Weight, graph_id,
};
use std::collections::{HashMap, HashSet};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Mutex, MutexGuard, PoisonError};

/// What the next dispatch was marked as where its kernel was chosen.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Mark {
    /// Matrix or attention arithmetic in this precision.
    Math(Precision),
    /// [`Mark::Math`] with the order the kernel sums in, on a device that declares it
    /// ([`PrecisionLog::int8_reading`]).
    Ordered(Precision, ReduceOrder),
    /// No arithmetic of its own; rounds what it writes, which is one buffer.
    Rounds(Rounds),
    /// [`Mark::Rounds`] for a dispatch that writes several buffers: which of them it rounds.
    RoundsTail(Rounds, Outputs),
    /// No arithmetic of its own, and nothing rounded.
    Neutral,
}

/// The outputs of a dispatch that writes several, in binding order: those it keeps in full
/// precision, then those it rounds (a fused producer's f32 result, then its int8 codes, scales
/// and sums).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Outputs {
    pub full: usize,
    pub rounded: usize,
}

impl Outputs {
    /// A fused producer's result, then the int8 codes, scales and sums of it.
    pub const RESULT_THEN_Q8: Self = Self {
        full: 1,
        rounded: 3,
    };
    /// A fused producer's result, then the two-code int8 buffers `(qa, dact, sact, qlo, slo)`.
    pub const RESULT_THEN_Q8_LO: Self = Self {
        full: 1,
        rounded: 5,
    };
}

/// A bound buffer: its handle and the offset it is bound at.
pub type BufKey = (u64, u64);

/// The op being lowered.
#[derive(Clone, Copy)]
struct OpenOp {
    role: OpRole,
    name: &'static str,
    /// The op's graph ([`graph_id`]).
    graph: u64,
    index: u32,
    part: Part,
    /// The KV formats the op reads or writes (K then V; one where they are the same).
    kv: [Option<DType>; 2],
    /// The data type of the weight each part of the op reads ([`part_weights`]).
    weights: PartWeights,
    dispatched: bool,
    tagged: bool,
}

/// The open op when [`infr_core::precision::classify`] does not name it: its dispatches are only
/// counted.
#[derive(Clone, Copy)]
struct OtherOp {
    name: &'static str,
    /// The op's graph ([`graph_id`]).
    graph: u64,
    index: u32,
}

/// The forward being executed.
#[derive(Clone, Copy)]
struct OpenForward {
    /// Its phase and graph ([`graph_id`]).
    key: (Phase, u64),
    /// Its number among that graph's forwards in that phase.
    n: u32,
    /// Whether an op of it was opened: a forward that replays a recording opens none.
    recorded: bool,
}

#[derive(Default)]
struct State {
    phase: Option<Phase>,
    op: Option<OpenOp>,
    /// The open op, when `op` is `None` because it is not classified.
    other: Option<OtherOp>,
    /// The dispatches recorded, counted by phase, whether the op is classified, and site.
    counts: HashMap<(Phase, bool, DispatchSite), u64>,
    /// The dispatches recorded outside every op of a phase, counted by site.
    unplaced: HashMap<UnplacedSite, u64>,
    /// The mark the next dispatch takes.
    next: Option<Mark>,
    forward: Option<OpenForward>,
    /// The forwards each graph has run in each phase.
    forwards_run: HashMap<(Phase, u64), GraphForwards>,
    /// Each distinct tag, with the forward it was filed in.
    tags: HashSet<(u32, DispatchTag)>,
    untagged: HashSet<Untagged>,
    inconsistent: HashSet<Inconsistent>,
    /// The rounding the last dispatch to write each buffer declared for it; a buffer its last
    /// writer did not round is absent.
    written: HashMap<BufKey, Rounds>,
}

/// One backend's precision log.
#[derive(Default)]
pub struct PrecisionLog {
    on: AtomicBool,
    /// [`int8_reading`] of the backend's device, settled by [`Self::resolve_orders`].
    int8_reading: Mutex<Option<&'static Int8Reading>>,
    state: Mutex<State>,
}

impl PrecisionLog {
    /// The log's state. Only a broken invariant of the log panics while it is held, so a
    /// poisoned lock is that bug.
    fn state(&self) -> MutexGuard<'_, State> {
        self.state
            .lock()
            .expect("no earlier panic inside the precision log")
    }

    pub(crate) fn enable(&self) {
        self.on.store(true, Ordering::Relaxed);
    }

    /// Settle, for the backend's `device`, the driver's part of the orders its dispatches declare.
    pub(crate) fn resolve_orders(&self, device: &DeviceFacts) {
        *self
            .int8_reading
            .lock()
            .unwrap_or_else(PoisonError::into_inner) = int8_reading(device);
    }

    /// What [`Self::resolve_orders`] found: how the device computes the int8 GEMVs' block terms,
    /// or `None` where that is not measured and they declare no order.
    pub(crate) fn int8_reading(&self) -> Option<&'static Int8Reading> {
        *self
            .int8_reading
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
    }

    pub(crate) fn on(&self) -> bool {
        self.on.load(Ordering::Relaxed)
    }

    /// File later dispatches under `phase`. A no-op while the log is off.
    pub(crate) fn set_phase(&self, phase: Phase) {
        if self.on() {
            // A canvas step sets its phase from a `Drop`, which must not panic while a panic
            // that poisoned the lock unwinds.
            self.state
                .lock()
                .unwrap_or_else(PoisonError::into_inner)
                .phase = Some(phase);
        }
    }

    /// The phase and number of the forward open, `None` when the log is off or none is.
    pub(crate) fn current_forward(&self) -> Option<(Phase, u32)> {
        let s = self.state();
        s.forward.map(|f| (f.key.0, f.n))
    }

    /// Open a forward of `graph` in the phase last set: the tags filed until
    /// [`Self::forwards_ran`] carry its number. Reopening the forward still open, as the
    /// execute after a declined chain does, keeps what that forward already recorded. A no-op
    /// while the log is off.
    pub(crate) fn begin_forward(&self, graph: &Graph) {
        if !self.on() {
            return;
        }
        let id = graph_id(graph);
        let mut s = self.state();
        let open = s.forward;
        s.forward = s.phase.map(|phase| {
            let key = (phase, id);
            let n = s.forwards_run.get(&key).map_or(0, |f| f.run);
            OpenForward {
                key,
                n,
                recorded: open.is_some_and(|o| o.key == key && o.n == n && o.recorded),
            }
        });
    }

    /// Close the open forward, which ran `n` forwards of its graph (a chained decode runs
    /// several from one recording). Every one replayed a recording but the first, when that one
    /// opened an op: it made the recording the rest replay. A forward opened but never run (a
    /// declined chain) is not counted, so the execute that runs it in its place takes its
    /// number.
    pub(crate) fn forwards_ran(&self, n: u32) {
        if !self.on() {
            return;
        }
        let mut s = self.state();
        if let Some(open) = s.forward.take() {
            let f = s.forwards_run.entry(open.key).or_default();
            let first_replayed = open.n + u32::from(open.recorded);
            f.replayed.extend(first_replayed..open.n + n);
            f.run += n;
        }
    }

    /// Close the open op and open `op`, the op at `index` of `graph`. A no-op while the log is
    /// off.
    pub(crate) fn begin_op(&self, graph: &Graph, index: usize, op: &Op) {
        if !self.on() {
            return;
        }
        let mut s = self.state();
        close(&mut s);
        let id = graph_id(graph);
        let phase = s.phase;
        if let Some(open) = s.forward.as_mut() {
            open.recorded |= Some(open.key) == phase.map(|p| (p, id));
        }
        let index = u32::try_from(index).expect("a graph holds fewer than 2^32 ops");
        let classified = infr_core::precision::classify(graph, op);
        s.other = classified.is_none().then(|| OtherOp {
            name: op.kind(),
            graph: id,
            index,
        });
        s.op = classified.map(|(role, name, kv)| OpenOp {
            role,
            name,
            graph: id,
            index,
            part: Part::Whole,
            kv,
            weights: part_weights(graph, op),
            dispatched: false,
            tagged: false,
        });
    }

    /// File the open op's later dispatches under `part`, until the op closes.
    pub(crate) fn set_part(&self, part: Part) {
        if let Some(op) = self.state().op.as_mut() {
            op.part = part;
        }
    }

    /// Close the open op: the end of a forward's ops.
    pub(crate) fn end_op(&self) {
        if self.on() {
            close(&mut self.state());
        }
    }

    /// Mark the next dispatch.
    pub(crate) fn mark_next(&self, m: Mark) {
        self.state().next = Some(m);
    }

    /// The mark the next dispatch would take, for a dispatcher that records one kernel as several
    /// dispatches and marks each the same.
    pub(crate) fn pending(&self) -> Option<Mark> {
        self.state().next
    }

    /// File one dispatch of `kernel` under the open op, with the mark set for it. `buffers` are
    /// the buffers it binds, the last `n_out` of them the ones it writes.
    ///
    /// # Panics
    /// If the dispatch is marked as rounding and `n_out` is not what the mark names: one for
    /// [`Mark::Rounds`], the sum of its [`Outputs`] for [`Mark::RoundsTail`].
    pub(crate) fn dispatched(&self, kernel: &'static str, buffers: &[BufKey], n_out: usize) {
        let mut s = self.state();
        let mark = s.next.take();
        let (reads, writes) = buffers.split_at(buffers.len() - n_out);
        match (s.phase, s.op, s.other) {
            (Some(phase), Some(op), _) => {
                count(&mut s, phase, true, op.graph, op.index, op.name, kernel);
                file(&mut s, phase, op, mark, kernel, reads);
            }
            (Some(phase), None, Some(o)) => {
                count(&mut s, phase, false, o.graph, o.index, o.name, kernel);
            }
            // No op open, or no phase: listed apart, under the open forward's phase only, so
            // that a dispatch between forwards is never filed in the phase last marked.
            _ if self.on() => {
                let op = s.op.map(|o| o.name).or_else(|| s.other.map(|o| o.name));
                let phase = match op {
                    Some(_) => None,
                    None => s.forward.map(|f| f.key.0),
                };
                let site = UnplacedSite { phase, op, kernel };
                *s.unplaced.entry(site).or_default() += 1;
            }
            _ => {}
        }
        let rounded = match mark {
            Some(Mark::Rounds(r)) => Some((
                r,
                Outputs {
                    full: 0,
                    rounded: 1,
                },
            )),
            Some(Mark::RoundsTail(r, outputs)) => Some((r, outputs)),
            _ => None,
        };
        if let Some((_, o)) = rounded {
            assert_eq!(
                o.full + o.rounded,
                writes.len(),
                "{kernel}: its rounding mark names {o:?}"
            );
        }
        for (i, w) in writes.iter().enumerate() {
            match rounded {
                Some((r, o)) if i >= o.full => {
                    s.written.insert(*w, r);
                }
                _ => {
                    s.written.remove(w);
                }
            }
        }
    }

    /// The rounding the log remembers for `buffer`.
    #[cfg(test)]
    pub(crate) fn written(&self, buffer: BufKey) -> Option<Rounds> {
        self.state().written.get(&buffer).copied()
    }

    /// Drop what the log remembers of `buffer`'s last writer: the buffer was freed (its handle may
    /// come back for another buffer) or the host wrote it. A no-op while the log is off.
    pub(crate) fn forget(&self, buffer: BufKey) {
        if self.on() {
            self.state
                .lock()
                .unwrap_or_else(PoisonError::into_inner)
                .written
                .remove(&buffer);
        }
    }

    /// Forget everything filed, so that a harness or resident reusing one backend reads one run at
    /// a time.
    pub(crate) fn reset(&self) {
        *self.state() = State::default();
    }

    /// Every distinct dispatch tag filed so far, in a fixed order, for the per-kernel harness that
    /// holds each one to the precision table.
    #[cfg(test)]
    pub(crate) fn tags(&self) -> Vec<DispatchTag> {
        let mut tags: Vec<DispatchTag> = self
            .state()
            .tags
            .iter()
            .map(|&(_, t)| t)
            .collect::<HashSet<_>>()
            .into_iter()
            .collect();
        tags.sort_by_key(|t| (t.phase, t.graph, t.index, t.part, t.kernel));
        tags
    }

    /// Every distinct dispatch filed so far as `(forward, phase, op index, kernel)`, sorted.
    #[cfg(test)]
    fn forward_tags(&self) -> Vec<(u32, Phase, u32, &'static str)> {
        let s = self.state();
        let mut v: Vec<_> = s
            .tags
            .iter()
            .map(|(f, t)| (*f, t.phase, t.index, t.kernel))
            .collect();
        v.sort_unstable();
        v.dedup();
        v
    }

    /// The report of everything filed so far.
    pub(crate) fn report(&self) -> PrecisionReport {
        let s = self.state();
        let mut report = PrecisionReport::from_forward_tags(
            s.tags.iter().map(|(f, t)| (*f, t)),
            s.forwards_run
                .iter()
                .map(|(&(phase, graph), f)| (phase, graph, f.clone())),
            &s.untagged,
            &s.inconsistent,
        );
        for (&(phase, classified, site), &n) in &s.counts {
            report.add_dispatches(phase, classified, site, n);
        }
        for (&site, &n) in &s.unplaced {
            report.add_unplaced(site, n);
        }
        report
    }
}

/// Count one dispatch of `kernel` under the op `name` at `index` of `graph`.
fn count(
    s: &mut State,
    phase: Phase,
    classified: bool,
    graph: u64,
    index: u32,
    name: &'static str,
    kernel: &'static str,
) {
    let site = DispatchSite {
        graph,
        index,
        op: name,
        kernel,
    };
    *s.counts.entry((phase, classified, site)).or_default() += 1;
}

/// File a dispatch of `kernel` with `mark` under the open `op`: its tag, an untagged record when
/// it carried no mark, and an inconsistent one when its precision disagrees with what wrote the
/// buffers it `reads`.
fn file(
    s: &mut State,
    phase: Phase,
    op: OpenOp,
    mark: Option<Mark>,
    kernel: &'static str,
    reads: &[BufKey],
) {
    let role = if op.part == Part::Router {
        OpRole::Router
    } else {
        op.role
    };
    let open = s.op.as_mut().expect("filed under an open op");
    open.dispatched = true;
    let (prec, order) = match mark {
        Some(Mark::Math(p)) => (Some(p), None),
        Some(Mark::Ordered(p, o)) => (Some(p), Some(o)),
        _ => (None, None),
    };
    open.tagged |= prec.is_some();
    if mark.is_none() && role != OpRole::KvWrite {
        s.untagged.insert(Untagged {
            phase,
            role,
            op: op.name,
            kernel: Some(kernel),
        });
    }
    if let Some(p) = prec {
        let inputs: Vec<Rounds> = reads
            .iter()
            .filter_map(|b| s.written.get(b))
            .copied()
            .collect();
        let mut flag = |read, weight| {
            s.inconsistent.insert(Inconsistent {
                phase,
                op: op.name,
                graph: op.graph,
                index: op.index,
                kernel,
                declared: p,
                read,
                weight,
            });
        };
        for &r in &inputs {
            if !p.accepts(r) {
                flag(Some(r), None);
            }
        }
        if let Some(needs) = p.needs()
            && !inputs.iter().any(|&r| needs(r))
        {
            flag(None, None);
        }
        // `Weight::F32` says the weight is stored F32, which exempts the dispatch from
        // `PhaseMath::mixed`: hold it to the weight the graph declares for this part.
        if let Precision::Linear {
            weight: Weight::F32,
            ..
        } = p
            && let Some(dt) = op.weights.of(op.part).filter(|&dt| dt != DType::F32)
        {
            flag(None, Some(dt));
        }
    }
    let rounds = match mark {
        Some(Mark::Rounds(r) | Mark::RoundsTail(r, _)) => Some(r),
        _ => None,
    };
    let router_row = crate::precision_table::is_f32_router_kernel(kernel);
    // A forward of another graph or phase than the open op's (an op opened outside an execute)
    // files as forward 0.
    let forward = match s.forward {
        Some(f) if f.key == (phase, op.graph) => f.n,
        _ => 0,
    };
    let mut add = |kv| {
        s.tags.insert((
            forward,
            DispatchTag {
                phase,
                role,
                op: op.name,
                graph: op.graph,
                index: op.index,
                part: op.part,
                prec,
                order,
                rounds,
                kv,
                kernel,
                router_row,
            },
        ));
    };
    match op.kv {
        [None, None] => add(None),
        kv => kv.into_iter().flatten().for_each(|f| add(Some(f))),
    }
}

/// Whether `arch` ([`DeviceFacts::arch`]) is a generation RADV's subgroup tree is measured on
/// ([`measures_subgroup_tree`]).
pub fn subgroup_tree_generation(arch: &str) -> bool {
    [
        DeviceArch::AmdRdna2,
        DeviceArch::AmdRdna3,
        DeviceArch::AmdRdna4,
    ]
    .into_iter()
    .any(|a| arch == arch_name(a))
}

/// Whether the tree `device`'s subgroup add combines lanes in is measured
/// ([`infr_core::emulate::order::adjacent_tree`]): on RDNA2, RDNA3 and RDNA4 under RADV only
/// (docs/backlog/per-kernel-int8-cases.md), and for the int8 lane model only at 32- or 64-wide
/// subgroups. The `int8_mmv` kernels pin no width, so the whole pinnable range must lie in that.
/// The wave64 path, which runs virtual 32-lane subgroups, is not measured.
pub fn measures_subgroup_tree(device: &DeviceFacts) -> bool {
    device.driver.as_deref() == Some(driver_name(vk::DriverId::MESA_RADV).as_str())
        && subgroup_tree_generation(device.arch)
        && !device.wave64
        && device.subgroup_min >= 32
        && device.subgroup_max <= 64
}

/// The driver's part of the int8 `native_mmv_mrow` order: the form each block term is computed
/// in, which their sources leave to the driver (no sum is `precise`). Measured per generation by
/// `int8_mmv_reproduces_its_order_bit_for_bit`, which names the form a device computes.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Int8Reading {
    /// The one-scale term of a format with no minimum.
    symmetric: Form,
    /// The one-scale term of a format with a minimum (Q4_K).
    with_min: Form,
    /// The two-scale term (Q6_K).
    halves: Form,
}

/// RADV's reading on RDNA2: every multiply-add of the accumulate fused.
///
/// Measured on the Raphael iGPU, at the one subgroup width the driver picked, under the Mesa
/// versions `docs/testing/gpu-tolerance/precision-and-op-tap.md` ("The precision report") records for each format. That
/// other RDNA2 parts, other Mesa versions and the other width compute the same is assumed, not
/// measured; the test says otherwise where one does not.
pub const RADV_RDNA2: Int8Reading = Int8Reading {
    // `fma(s·dA, I, acc)`.
    symmetric: Form::MinAfterDotFused,
    // `fma(−m, sA, fma(s·dA, I, acc))`.
    with_min: Form::MinAfterBothFused,
    // `fma(dA, fma(s₁, I₁, s₀·I₀), acc)`.
    halves: Form::Halves {
        inner: HalfFused::Second,
        outer_fused: true,
    },
};

/// RADV's reading on RDNA3: the forms and the tree of [`RADV_RDNA2`].
///
/// Measured on the RX 7900 XTX, under one Mesa version and at the one subgroup width the driver
/// picked (`docs/testing/gpu-tolerance/precision-and-op-tap.md`, "The precision report"). That other RDNA3 parts, other
/// Mesa versions and the other width compute the same is assumed, not measured; the test says
/// otherwise where one does not.
pub const RADV_RDNA3: Int8Reading = RADV_RDNA2;

/// RADV's reading on RDNA4: the forms and the tree of [`RADV_RDNA2`].
///
/// Measured on the RX 9060 XT, under one Mesa version and at the one subgroup width the driver
/// picked (`docs/testing/gpu-tolerance/precision-and-op-tap.md`, "The precision report"). That other RDNA4 parts, other
/// Mesa versions and the other width compute the same is assumed, not measured; the test says
/// otherwise where one does not.
pub const RADV_RDNA4: Int8Reading = RADV_RDNA2;

impl Int8Reading {
    /// The order a dispatch of a kernel declaring `order` sums in, over a weight with a block
    /// minimum (`min`) or without; `None` for a term this reading has no form for.
    pub(crate) fn declare(&self, order: Int8Order, min: bool) -> Option<ReduceOrder> {
        let form = match (order.term, min) {
            (Term::ScaledThenMinusMin, false) => self.symmetric,
            (Term::ScaledThenMinusMin, true) => self.with_min,
            (Term::HalvesThenScale, false) => self.halves,
            _ => return None,
        };
        Some(ReduceOrder::Int8Lanes { order, form })
    }
}

/// How `device` computes the int8 `native_mmv_mrow` kernels' block terms, or `None` where that
/// is not measured: it then declares nothing, so its reports and cache keys say nothing about
/// the order.
pub fn int8_reading(device: &DeviceFacts) -> Option<&'static Int8Reading> {
    if !measures_subgroup_tree(device) {
        return None;
    }
    [
        (DeviceArch::AmdRdna2, &RADV_RDNA2),
        (DeviceArch::AmdRdna3, &RADV_RDNA3),
        (DeviceArch::AmdRdna4, &RADV_RDNA4),
    ]
    .into_iter()
    .find_map(|(arch, reading)| (device.arch == arch_name(arch)).then_some(reading))
}

/// The data type of the weight each part of a projection op reads, as the graph declares it:
/// `None` for a part that reads no weight the log knows of (attention, a KV store, a routed-expert
/// FFN's dispatches before it names a part). Where a part reads two weights (the experts' gate
/// and up banks), a non-F32 one is the one kept, so that `Weight::F32` over either is caught.
/// The two are folded because the log cannot tell them apart: the adapter files the gate and up
/// GEMMs alike under [`Part::ExpertsGateUp`], and no dispatch says which bank it read. The cost is
/// that a correct `Weight::F32` over an F32 gate bank beside a quantized up bank is flagged too;
/// telling them apart needs a part per bank.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
struct PartWeights {
    whole: Option<DType>,
    router: Option<DType>,
    gate_up: Option<DType>,
    down: Option<DType>,
}

impl PartWeights {
    fn of(self, part: Part) -> Option<DType> {
        match part {
            Part::Whole => self.whole,
            Part::Router => self.router,
            Part::ExpertsGateUp => self.gate_up,
            Part::ExpertsDown => self.down,
        }
    }
}

/// [`PartWeights`] of `op` in `graph`.
fn part_weights(graph: &Graph, op: &Op) -> PartWeights {
    let dt = |t| graph.desc(t).dtype;
    match op {
        Op::Linear { weight, .. } => PartWeights {
            whole: Some(dt(*weight)),
            ..PartWeights::default()
        },
        Op::MoeRoute { router, .. } => PartWeights {
            whole: Some(dt(*router)),
            ..PartWeights::default()
        },
        Op::MoeFfn {
            router,
            gate_exps,
            up_exps,
            down_exps,
            ..
        } => {
            let (gate, up) = (dt(*gate_exps), dt(*up_exps));
            PartWeights {
                whole: None,
                router: Some(dt(*router)),
                gate_up: Some(if gate == DType::F32 { up } else { gate }),
                down: Some(dt(*down_exps)),
            }
        }
        _ => PartWeights::default(),
    }
}

/// Close `s`'s open op, keeping it as untagged when it dispatched and none of its dispatches
/// carried a precision, for a role that always does arithmetic. A mark still pending is dropped:
/// it belonged to a dispatch that was never recorded.
fn close(s: &mut State) {
    s.next = None;
    s.other = None;
    let (Some(op), Some(phase)) = (s.op.take(), s.phase) else {
        return;
    };
    if op.dispatched && !op.tagged && op.role != OpRole::KvWrite {
        s.untagged.insert(Untagged {
            phase,
            role: op.role,
            op: op.name,
            kernel: None,
        });
    }
}

// ─── the precisions the recorder declares ─────────────────────────────────────────────────

/// `quant_q8.comp`'s plain build.
pub const Q8_PLAIN: Int8Quant = Int8Quant {
    block: Int8Block::B32,
    variant: Int8Variant::Plain,
    scale: ScaleType::F16,
    rounding: QRound::TiesEven,
};

/// `quant_q8.comp -DHI`.
pub const Q8_OUTLIER: Int8Quant = Int8Quant {
    variant: Int8Variant::Outlier,
    ..Q8_PLAIN
};

/// `quant_q8.comp -DLO`.
pub const Q8_TWO_CODE: Int8Quant = Int8Quant {
    variant: Int8Variant::TwoCode,
    ..Q8_PLAIN
};

/// `quant_q8_row.comp`.
pub const Q8_ROW: Int8Quant = Int8Quant {
    block: Int8Block::Row,
    ..Q8_PLAIN
};

/// The plain quantizer fused into `native_mmv_mrow -DFUSE_QUANT`, whose scales and sums stay
/// f32.
pub const Q8_FUSED: Int8Quant = Int8Quant {
    scale: ScaleType::F32,
    ..Q8_PLAIN
};

/// An f32 kernel over native f32 weights (no dequantization or widening): `native_gemv_f32*`,
/// `native_gemv_f32_mo`, `native_gemm_fma_f32`, `native_gemm_ab_f32`, `e2b_gate`.
pub const F32_WEIGHT_LINEAR: Precision = Precision::Linear {
    act: Act::F32,
    weight: Weight::F32,
    acc: Acc::F32,
};

/// An f32 kernel over weights decoded exactly: the dequantizing GEMVs and the fp32 GEMMs.
pub const F32_LINEAR: Precision = Precision::Linear {
    act: Act::F32,
    weight: Weight::Widened,
    acc: Acc::F32,
};

/// An int8 GEMM or GEMV over the weight's codes, reading activations `quant` wrote. Every int8
/// kernel takes a weight's minimum per 32-element block (Q4_K, Q5_K, Q4_1, Q5_1) against the
/// block sum its quantizer stored, so each declares [`MinSum::Stored`] whatever format it runs
/// on, and a routed-expert FFN's split gate and up GEMMs, whose formats can differ, declare
/// alike. The row quantizer stores no sum and no kernel reading it has a minimum.
pub const fn int8(quant: Int8Quant) -> Precision {
    let min = match quant.block {
        Int8Block::B32 => MinSum::Stored,
        Int8Block::Row => MinSum::None,
    };
    Precision::Linear {
        act: Act::Int8 {
            quant,
            fused: false,
        },
        weight: Weight::Int8Codes { min },
        acc: Acc::I32,
    }
}

/// The int8 GEMV that quantizes its own activations ([`Q8_FUSED`]).
pub const INT8_FUSED: Precision = Precision::Linear {
    act: Act::Int8 {
        quant: Q8_FUSED,
        fused: true,
    },
    weight: Weight::Int8Codes {
        min: MinSum::Stored,
    },
    acc: Acc::I32,
};

/// An f16 cooperative-matrix (or cooperative-vector) kernel over a weight of format `dt` staged
/// as f16.
pub fn f16_operand(dt: DType) -> Precision {
    Precision::Linear {
        act: Act::F16,
        weight: Weight::f16_from(dt),
        acc: Acc::F32,
    }
}

/// An f16 cooperative-matrix kernel over row-scaled f16 activations (`gemm.act_scale = row`) and
/// a weight of format `dt` staged as f16.
pub fn f16_row_scaled_operand(dt: DType) -> Precision {
    Precision::Linear {
        act: Act::F16RowScaled,
        weight: Weight::f16_from(dt),
        acc: Acc::F32,
    }
}

/// A bf16 kernel over a weight of format `dt` staged as bf16.
pub fn bf16_operand(dt: DType) -> Precision {
    Precision::Linear {
        act: Act::Bf16,
        weight: Weight::bf16_from(dt),
        acc: Acc::F32,
    }
}

/// The FP8 cooperative-matrix GEMM: row-scaled FP8 activations, the Q8_0 weight cast to FP8.
pub const FP8: Precision = Precision::Linear {
    act: Act::Fp8,
    weight: Weight::Fp8,
    acc: Acc::F32,
};

/// Attention with an f16 Q, K and V read as `k` and `v`, and scores and probabilities in f32
/// registers: the scalar decode and non-coopmat prefill kernels.
pub const fn attn_f32(k: KvRead, v: KvRead) -> Precision {
    Precision::Attention {
        q: Round::F16,
        k,
        v,
        s: Round::None,
        p: Round::None,
        acc: Acc::F32,
        q_scaled: false,
        kv_tile: None,
        kv_tile_aligned: false,
    }
}

/// [`attn_f32`] over K and V as stored.
pub const ATTN_F32: Precision = attn_f32(KvRead::Stored, KvRead::Stored);

/// Cooperative-matrix flash attention reading K and V as `k` and `v`: f32 scores, f16
/// probabilities into P·V against each [`FLASH_KV_TILE`]-key block's running max.
pub const fn attn_flash(k: KvRead, v: KvRead) -> Precision {
    Precision::Attention {
        q: Round::F16,
        k,
        v,
        s: Round::None,
        p: Round::F16,
        acc: Acc::F32,
        q_scaled: false,
        kv_tile: Some(FLASH_KV_TILE as u32),
        kv_tile_aligned: false,
    }
}

/// [`attn_flash`] over K and V as stored.
pub const ATTN_FLASH: Precision = attn_flash(KvRead::Stored, KvRead::Stored);

/// Keys per online-softmax block of `attn_flash_cm8` at head dims 128 and 256 (its `BN`).
const FLASH_CM8_TILES: [u32; 2] = [32, 64];

/// The flash prefill on 8x8x16 cooperative matrices: f32 scores, and probabilities scaled by 2^15
/// around their f16 rounding, against the running max of blocks of `tile` keys that lie on
/// multiples of `tile`, which is what lets it take sliding-window layers.
const fn attn_flash_cm8_tile(tile: u32) -> Precision {
    Precision::Attention {
        q: Round::F16,
        k: KvRead::Stored,
        v: KvRead::Stored,
        s: Round::None,
        p: Round::F16Exp15,
        acc: Acc::F32,
        q_scaled: false,
        kv_tile: Some(tile),
        kv_tile_aligned: true,
    }
}

/// [`attn_flash_cm8`]'s two declarations.
pub const ATTN_FLASH_CM8_HD128: Precision = attn_flash_cm8_tile(FLASH_CM8_TILES[0]);
pub const ATTN_FLASH_CM8_HD256: Precision = attn_flash_cm8_tile(FLASH_CM8_TILES[1]);

/// What `attn_flash_cm8` computes in at head dim `hd`, 128 or 256.
pub const fn attn_flash_cm8(hd: usize) -> Precision {
    if hd == 128 {
        ATTN_FLASH_CM8_HD128
    } else {
        ATTN_FLASH_CM8_HD256
    }
}

/// The three-pass cooperative-matrix attention: Q scaled and rounded to f16 again by Q·Kᵀ, which
/// stores f32 scores, and the softmax overwrites them with f16 probabilities. Every dispatch of
/// the op declares it alike, `attn_pv`'s too, so that the op files one precision.
pub const ATTN_THREE_PASS: Precision = Precision::Attention {
    q: Round::F16,
    k: KvRead::Stored,
    v: KvRead::Stored,
    s: Round::None,
    p: Round::F16,
    acc: Acc::F32,
    q_scaled: true,
    kv_tile: None,
    kv_tile_aligned: false,
};

/// [`ATTN_THREE_PASS`] with the scores rounded to f16 as well: the `F16_SCORES` builds of the
/// three-pass kernels, which take a tile too big to bind at 4 bytes a score.
pub const ATTN_THREE_PASS_S16: Precision = Precision::Attention {
    q: Round::F16,
    k: KvRead::Stored,
    v: KvRead::Stored,
    s: Round::F16,
    p: Round::F16,
    acc: Acc::F32,
    q_scaled: true,
    kv_tile: None,
    kv_tile_aligned: false,
};

/// Attention over an f32 Q and exactly decoded K and V, all in f32: multi-head latent attention
/// (`mla.comp`) and the standalone causal kernel (`attn.comp`).
pub const ATTN_F32_Q: Precision = Precision::Attention {
    q: Round::None,
    k: KvRead::Stored,
    v: KvRead::Stored,
    s: Round::None,
    p: Round::None,
    acc: Acc::F32,
    q_scaled: false,
    kv_tile: None,
    kv_tile_aligned: false,
};

/// How an attention kernel reads its K and V when `dt` names the quantized format it decodes
/// inline and rounds to f16 as the dequantize prepass would store it (`attn_partial`'s
/// `mlround`, the flash kernels' `-DDEQUANT` staging), or `None` when it reads them as stored.
pub fn kv_inline(dt: Option<DType>) -> KvRead {
    match dt {
        Some(_) => KvRead::F16Inline,
        None => KvRead::Stored,
    }
}

/// A KV store of a source rounded to f16 (the roped K) or kept f32 (V) into a cache of `dst`.
pub fn kv_store(src_f16: bool, dst: DType) -> Rounds {
    Rounds::Kv {
        src: if src_f16 { Round::F16 } else { Round::None },
        dst,
    }
}

#[cfg(test)]
#[path = "precision_tests.rs"]
mod tests;

#[cfg(test)]
#[path = "precision_dispatch_tests.rs"]
mod dispatch_tests;
