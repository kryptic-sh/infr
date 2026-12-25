//! A test tap on the ops of a Vulkan forward: the bytes each tapped op's kernels read and the
//! bytes they wrote, copied into host buffers by the forward's own command buffer, so that a test
//! can run the same op elsewhere on the same inputs
//! (`docs/testing/gpu-tolerance.md`, "The op tap"). Off unless a test starts it on the thread that
//! executes the graphs, as `infr_cpu::op_tap` is; no config, environment or command-line switch
//! reaches it.
//!
//! The graph is not changed: no output is added, so fusion and kernel choice are the untapped
//! run's. The copies are recorded between ops, each between two full barriers, outside the
//! recorder's hazard tracking and unseen by the precision log and the dispatch counts. Those
//! barriers would also order a pair of dispatches that lacks a barrier of its own, so a tapped run
//! cannot show such a race.
//!
//! A fused pair is one unit ([`TappedUnit::ops`]): what the fused kernel reads, and what it writes.
//! A unit's forward is filed under the phase and number the precision log gives it, so a tap
//! captures only where the backend records precision
//! ([`crate::VulkanBackend::record_precision`]).

use crate::VulkanBackend;
use infr_core::backend::{Buffer, BufferUsage};
use infr_core::error::Result;
use infr_core::graph::{Graph, TensorKind};
use infr_core::precision::Phase;
use infr_core::{Backend, TensorId};
use std::cell::RefCell;
use std::collections::{HashMap, HashSet};
use std::sync::Arc;
use std::sync::atomic::{AtomicU64, Ordering};

/// Which ops to tap: `(graph, op index)`.
type Keep = Arc<dyn Fn(&Graph, usize) -> bool + Send + Sync>;

/// One op, or one fused pair, as one forward ran it.
#[derive(Clone)]
pub struct TappedUnit {
    pub phase: Phase,
    /// The number of the forward among its graph's in its phase, as the precision log counts.
    pub forward: u32,
    /// The position the unit's kernels read from the replay's `params`, for a unit of the replay's
    /// lowering: its graph's own `pos` and `kv_len` are then not what ran. `None` for a static
    /// recording, which runs the graph's.
    pub live_pos: Option<u32>,
    pub graph: Arc<Graph>,
    /// The indices in [`Self::graph`] of the ops the unit's kernels computed, in order.
    pub ops: Vec<usize>,
    /// Every tensor the unit reads from memory, weights included, with its bytes as the unit
    /// found them.
    pub inputs: Vec<(TensorId, Arc<Vec<u8>>)>,
    /// Every tensor the unit writes, with its bytes as the unit left them.
    pub outputs: Vec<(TensorId, Arc<Vec<u8>>)>,
}

/// An op the filter chose that was not captured, and why.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Untapped {
    pub graph: u64,
    pub op: usize,
    pub why: &'static str,
}

/// What a tap captured, in execution order.
#[derive(Clone, Default)]
pub struct Tapped {
    pub units: Vec<TappedUnit>,
    pub untapped: Vec<Untapped>,
}

struct State {
    /// Which [`start`] this is, across threads.
    session: u64,
    keep: Keep,
    tapped: Tapped,
    /// Weights read back so far: they do not change between forwards.
    weights: HashMap<WeightKey, Arc<Vec<u8>>>,
}

/// A weight's buffer: its address, Vulkan handle, offset and size, so that a buffer allocated
/// where a freed one was is not taken for it.
type WeightKey = (usize, ash::vk::Buffer, usize, usize);

/// The number of [`start`] calls so far.
static SESSIONS: AtomicU64 = AtomicU64::new(0);

thread_local! {
    static STATE: RefCell<Option<State>> = const { RefCell::new(None) };
}

/// Start tapping the ops `keep` chooses on this thread, dropping anything captured before.
pub fn start(keep: impl Fn(&Graph, usize) -> bool + Send + Sync + 'static) {
    STATE.with(|s| {
        *s.borrow_mut() = Some(State {
            session: SESSIONS.fetch_add(1, Ordering::Relaxed),
            keep: Arc::new(keep),
            tapped: Tapped::default(),
            weights: HashMap::new(),
        });
    });
}

/// Stop tapping and return everything captured since [`start`].
pub fn take() -> Tapped {
    STATE.with(|s| s.borrow_mut().take().map_or_default(|s| s.tapped))
}

/// The [`start`] in force on this thread, `None` while it is not tapped.
pub(crate) fn session() -> Option<u64> {
    with_state(|s| s.session)
}

/// Whether a recording whose tap is `tap` was made under another tap state than this thread's: a
/// tape recorded untapped would replay uncaptured, and a tapped one would go on copying, so the
/// adapter drops it and records again.
pub(crate) fn stale(tap: Option<&ForwardTap>) -> bool {
    tap.map(|t| t.session) != session()
}

fn with_state<R>(f: impl FnOnce(&mut State) -> R) -> Option<R> {
    STATE.with(|s| s.borrow_mut().as_mut().map(f))
}

/// One input of a unit of the recording.
enum Read {
    /// Copied to a host buffer by the recording, this many bytes.
    Staged(Box<dyn Buffer>, usize),
    Weight(Arc<Vec<u8>>),
}

struct Pending {
    ops: Vec<usize>,
    inputs: Vec<(TensorId, Read)>,
    outputs: Vec<(TensorId, Box<dyn Buffer>, usize)>,
}

/// The tap of one recording: the host buffers its copies fill. It lives as long as the recording
/// that writes them.
pub(crate) struct ForwardTap {
    session: u64,
    keep: Keep,
    graph: Arc<Graph>,
    units: Vec<Pending>,
    /// The unit [`Self::before`] opened and [`Self::after`] has not closed.
    open: Option<Pending>,
}

/// The tensors the unit of `ops` reads from memory and those it writes. A tensor one op of a
/// fused pair hands the next is neither read from outside nor, unless `keep_first_out`, written
/// as an output: `Add + RmsNorm` keeps the residual `add_dst` written by the first op, while
/// `Linear + Add`, `MoeFfn + Add` and `Rope + WriteKv` elide the first op's intermediate write.
fn unit_io(graph: &Graph, ops: &[usize], keep_first_out: bool) -> (Vec<TensorId>, Vec<TensorId>) {
    let mut reads = Vec::new();
    let mut within = HashSet::new();
    let mut writes = Vec::new();
    for (at, &i) in ops.iter().enumerate() {
        let (ins, outs) = graph.ops[i].io();
        for id in ins {
            if !within.contains(&id) && !reads.contains(&id) {
                reads.push(id);
            }
        }
        within.extend(outs.iter().copied());
        if at + 1 == ops.len() || keep_first_out {
            for id in outs {
                if !writes.contains(&id) {
                    writes.push(id);
                }
            }
        }
    }
    (reads, writes)
}

/// The bytes of tensor `id` in `buffer`: its own, without the padding rows a scratch buffer has,
/// or the whole buffer for a format with no dense size.
fn tensor_bytes(graph: &Graph, id: TensorId, buffer: &dyn Buffer) -> Result<usize> {
    let desc = graph.desc(id);
    let whole = crate::as_vk_buf(buffer)?.size;
    Ok(desc
        .dtype
        .dense_bytes(desc.numel())
        .map_or(whole, |n| n.min(whole)))
}

fn download(be_: &VulkanBackend, buffer: &dyn Buffer, bytes: usize) -> Result<Arc<Vec<u8>>> {
    let mut out = vec![0u8; bytes];
    be_.download(buffer, &mut out)?;
    Ok(Arc::new(out))
}

impl ForwardTap {
    /// The tap of a recording of `graph`, or `None` when no test taps this thread.
    pub(crate) fn open(graph: &Graph) -> Option<Self> {
        let (session, keep) = with_state(|s| (s.session, s.keep.clone()))?;
        Some(Self {
            session,
            keep,
            graph: Arc::new(graph.clone()),
            units: Vec::new(),
            open: None,
        })
    }

    /// Record the copies of what the unit of `ops` reads, ahead of its dispatches.
    pub(crate) fn before<'a>(
        &mut self,
        be_: &VulkanBackend,
        rec: &crate::recorder::Recorder<'_>,
        ops: Vec<usize>,
        keep_first_out: bool,
        resolve: impl Fn(TensorId) -> Result<&'a dyn Buffer>,
    ) -> Result<()> {
        if !ops.iter().any(|&i| (self.keep)(&self.graph, i)) {
            return Ok(());
        }
        let (reads, writes) = unit_io(&self.graph, &ops, keep_first_out);
        let mut inputs = Vec::new();
        for id in reads {
            let src = resolve(id)?;
            let read = if self.graph.tensors[id.0 as usize].kind == TensorKind::Weight {
                let vb = crate::as_vk_buf(src)?;
                let key = (
                    crate::pager::buffer_identity(src),
                    vb.buffer,
                    vb.sub_offset,
                    vb.size,
                );
                let cached = with_state(|s| s.weights.get(&key).cloned()).flatten();
                let bytes = match cached {
                    Some(b) => b,
                    None => {
                        let b = download(be_, src, vb.size)?;
                        with_state(|s| s.weights.insert(key, b.clone()));
                        b
                    }
                };
                Read::Weight(bytes)
            } else {
                let len = tensor_bytes(&self.graph, id, src)?;
                let dst =
                    be_.alloc_uninit(len.next_multiple_of(4).max(4), BufferUsage::Readback)?;
                rec.tap_copy(src, dst.as_ref(), len);
                Read::Staged(dst, len)
            };
            inputs.push((id, read));
        }
        let mut outputs = Vec::new();
        for id in writes {
            let len = tensor_bytes(&self.graph, id, resolve(id)?)?;
            let dst = be_.alloc_uninit(len.next_multiple_of(4).max(4), BufferUsage::Readback)?;
            outputs.push((id, dst, len));
        }
        self.open = Some(Pending {
            ops,
            inputs,
            outputs,
        });
        Ok(())
    }

    /// Record the copies of what the open unit wrote, behind its dispatches.
    pub(crate) fn after<'a>(
        &mut self,
        rec: &crate::recorder::Recorder<'_>,
        resolve: impl Fn(TensorId) -> Result<&'a dyn Buffer>,
    ) -> Result<()> {
        if let Some(unit) = self.open.take() {
            for (id, dst, len) in &unit.outputs {
                rec.tap_copy(resolve(*id)?, dst.as_ref(), *len);
            }
            self.units.push(unit);
        }
        Ok(())
    }

    /// Report the chosen ops among `ops` as not captured.
    pub(crate) fn skipped(&self, ops: &[usize], why: &'static str) {
        let graph = infr_core::precision::graph_id(&self.graph);
        for &op in ops {
            if (self.keep)(&self.graph, op) {
                with_state(|s| s.tapped.untapped.push(Untapped { graph, op, why }));
            }
        }
    }

    /// Read back what the recording's last submit, now complete, copied, `live_pos` being
    /// [`TappedUnit::live_pos`].
    pub(crate) fn collect(&self, be_: &VulkanBackend, live_pos: Option<u32>) -> Result<()> {
        let Some((phase, forward)) = be_.precision_log().current_forward() else {
            let all: Vec<usize> = self.units.iter().flat_map(|u| u.ops.clone()).collect();
            let graph = infr_core::precision::graph_id(&self.graph);
            for op in all {
                with_state(|s| {
                    s.tapped.untapped.push(Untapped {
                        graph,
                        op,
                        why: "the backend records no precision, so the forward has no phase",
                    })
                });
            }
            return Ok(());
        };
        for unit in &self.units {
            let mut inputs = Vec::new();
            for (id, read) in &unit.inputs {
                let bytes = match read {
                    Read::Staged(buffer, len) => download(be_, buffer.as_ref(), *len)?,
                    Read::Weight(bytes) => bytes.clone(),
                };
                inputs.push((*id, bytes));
            }
            let mut outputs = Vec::new();
            for (id, buffer, len) in &unit.outputs {
                outputs.push((*id, download(be_, buffer.as_ref(), *len)?));
            }
            let unit = TappedUnit {
                phase,
                forward,
                live_pos,
                graph: self.graph.clone(),
                ops: unit.ops.clone(),
                inputs,
                outputs,
            };
            with_state(|s| s.tapped.units.push(unit));
        }
        Ok(())
    }
}

/// The unit the adapter lowers at `op_idx`: the op, and the one a fusion folded into it. `folded`
/// is `Some(keep_first_out)` when the op absorbs the next one (`keep_first_out` true for
/// `Add + RmsNorm`, whose residual output stays live).
pub(crate) fn unit_at(graph: &Graph, op_idx: usize, folded: Option<bool>) -> Vec<usize> {
    debug_assert!(
        folded.is_none() || op_idx + 1 < graph.ops.len(),
        "a folded op needs its absorbed neighbor at op_idx + 1"
    );
    match folded {
        Some(_) => vec![op_idx, op_idx + 1],
        None => vec![op_idx],
    }
}

/// [`ForwardTap::before`] where a test taps, nothing otherwise.
pub(crate) fn before<'a>(
    tap: &mut Option<ForwardTap>,
    be_: &VulkanBackend,
    rec: &crate::recorder::Recorder<'_>,
    op_idx: usize,
    folded: Option<bool>,
    resolve: impl Fn(TensorId) -> Result<&'a dyn Buffer>,
) -> Result<()> {
    match tap {
        Some(t) => {
            let ops = unit_at(&t.graph, op_idx, folded);
            t.before(be_, rec, ops, folded.unwrap_or(false), resolve)
        }
        None => Ok(()),
    }
}
