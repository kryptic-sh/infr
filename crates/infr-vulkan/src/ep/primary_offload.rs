//! Primary-offload execution for [`ExpertParallelBackend`]: rank 0 (primary dGPU) owns all KV
//! caches and executes all non-MoE ops, while offload ranks `1..world` (e.g. UMA iGPU) compile and
//! execute only single-op `Op::MoeFfn` segments over dispatched `[m, hidden]` activations, reducing
//! their partials back into rank 0.

use std::collections::{HashMap, HashSet};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex};

use infr_core::backend::{Backend, Bindings, Buffer, BufferUsage, Plan};
use infr_core::config::AllReduceDType;
use infr_core::error::Result;
use infr_core::graph::{Graph, Op, TensorKind};
use infr_core::tensor::{DType, TensorDesc, TensorId};

use super::{ExpertParallelBackend, as_ep, collect_moe_bank_info, validate_ep_bands};
use crate::p2p::{
    P2pExport, P2pHandleType, P2pPairOutcome, P2pPlacement, p2p_export_and_import_pair,
};
use crate::{VulkanBackend, be};

/// Maximum cached `(bytes)` / `(bytes, dtype)` primary-offload transports per backend.
const PRIMARY_OFFLOAD_CACHE_CAPACITY: usize = 4;

type ExportAndImports = (Box<P2pExport>, Vec<Box<dyn Buffer>>);
type PrimaryExport = (Box<P2pExport>, Vec<Box<dyn Buffer>>, P2pPlacement);
type ReduceCacheEntry = ((usize, DType), Arc<ReduceToPrimary>);

/// One compiled segment in `PrimaryOffload` mode.
pub(super) enum PrimarySegment {
    /// Non-MoE ops (embeddings, attention, KV, norms, dense, residual add, LM head, sampling)
    /// compiled and executed ONLY on rank 0.
    PrimaryOnly {
        plan: Box<dyn Plan>,
        needed: Vec<TensorId>,
        pos_dep: bool,
    },
    /// A single `Op::MoeFfn` compiled across all ranks: rank 0 runs its band on its own buffers,
    /// while offload ranks `1..world` run ONLY this `Op::MoeFfn` on dispatched input buffers and
    /// write partial outputs reduced back into rank 0's `dst`.
    Moe {
        /// `plans[r]` is rank `r`'s compiled 1-op `Op::MoeFfn` plan (`len == world`).
        plans: Vec<Box<dyn Plan>>,
        /// Tensors read/written by this `Op::MoeFfn` (for binding).
        needed: Vec<TensorId>,
        /// Activation input tensors to dispatch from rank 0 -> offload ranks `1..world` before
        /// running (`x`, plus `router_x` when distinct, plus `expert_ids` when present).
        dispatch_inputs: Vec<(TensorId, Arc<DispatchTransport>)>,
        /// The MoE `dst` tensor whose partial outputs on offload ranks `1..world` are reduced into
        /// rank 0's `dst`.
        dst: TensorId,
    },
}

/// The lowered + partitioned form of a `PrimaryOffload` EP graph.
pub(super) struct PreparedPrimaryOffload {
    lowered: Graph,
    pub(super) segments: Vec<PrimarySegment>,
    /// Persistent rank-0-only buffers for `Internal` tensors crossing segment cuts on rank 0.
    primary_boundary: HashMap<TensorId, Box<dyn Buffer>>,
    /// Per-offload-rank (`r - 1`) reusable input buffers keyed by `TensorId`, receiving dispatched
    /// `[m, hidden]` MoE inputs from rank 0.
    offload_inputs: HashMap<TensorId, Vec<Box<dyn Buffer>>>,
    /// Per-offload-rank (`r - 1`) reusable partial output buffer (`reduce_bytes`), written by each
    /// offload rank's `Op::MoeFfn` and reduced into rank 0's `dst`.
    offload_dst: Vec<Box<dyn Buffer>>,
    /// Cached cross-device reduce-to-primary transport (offload ranks `1..world` -> rank 0).
    reduce: Arc<ReduceToPrimary>,
}

/// Transport that copies an activation tensor of `bytes` from rank 0 (primary) to every offload
/// rank `1..world`, using `dma-buf` P2P (`DeviceLocal` or `HostSysmem`) with host-bounce fallback.
pub(super) struct DispatchTransport {
    bytes: usize,
    mode: DispatchMode,
    lock: Mutex<()>,
}

enum DispatchMode {
    /// No offload ranks (`world == 1`).
    SingleRank,
    /// Host-less `dma-buf` P2P: rank 0 exports one buffer, each offload rank `1..world` imports
    /// it. `imported` is declared BEFORE `export` so imported aliases drop before the export.
    P2p {
        imported: Vec<Box<dyn Buffer>>,
        export: Box<P2pExport>,
    },
    /// Host-bounce fallback: download on rank 0 -> upload to each offload rank `1..world`.
    Host { scratch: Mutex<Vec<u8>> },
}

impl DispatchTransport {
    fn new(ranks: &[VulkanBackend], bytes: usize, try_p2p: bool) -> Result<(Self, bool)> {
        let w = ranks.len();
        if w <= 1 {
            return Ok((
                Self {
                    bytes,
                    mode: DispatchMode::SingleRank,
                    lock: Mutex::new(()),
                },
                try_p2p,
            ));
        }
        if try_p2p {
            match try_export_from_primary(ranks, bytes) {
                Ok((export, imported, placement)) => {
                    tracing::info!(
                        "ep primary-offload dispatch: rank 0 -> {} offload rank(s), {bytes} bytes \
                         ({placement:?} dma-buf)",
                        w - 1
                    );
                    return Ok((
                        Self {
                            bytes,
                            mode: DispatchMode::P2p { imported, export },
                            lock: Mutex::new(()),
                        },
                        true,
                    ));
                }
                Err(e) => {
                    tracing::warn!(
                        "ep primary-offload dispatch: P2P unavailable ({e}); using host-bounce"
                    );
                }
            }
        }
        Ok((
            Self {
                bytes,
                mode: DispatchMode::Host {
                    scratch: Mutex::new(vec![0u8; bytes]),
                },
                lock: Mutex::new(()),
            },
            false,
        ))
    }

    fn dispatch(
        &self,
        ranks: &[VulkanBackend],
        src_on_0: &dyn Buffer,
        dsts_on_offload: &[Box<dyn Buffer>],
    ) -> Result<()> {
        let _guard = self.lock.lock().expect("ep dispatch lock poisoned");
        let n_offload = ranks.len().saturating_sub(1);
        if n_offload == 0 {
            return Ok(());
        }
        if dsts_on_offload.len() != n_offload {
            return Err(be(format!(
                "ep primary-offload dispatch: dst count {} != offload rank count {n_offload}",
                dsts_on_offload.len()
            )));
        }
        match &self.mode {
            DispatchMode::SingleRank => Ok(()),
            DispatchMode::P2p { export, imported } => {
                ranks[0].p2p_publish_copy(src_on_0, export.buffer(), self.bytes)?;
                crate::multi::run_ranks_parallel(n_offload, |i| {
                    ranks[i + 1].p2p_gather_copy(
                        imported[i].as_ref(),
                        dsts_on_offload[i].as_ref(),
                        self.bytes,
                    )
                })
            }
            DispatchMode::Host { scratch } => {
                let mut host = scratch.lock().expect("ep dispatch scratch poisoned");
                ranks[0].download(src_on_0, &mut host)?;
                let bytes: &[u8] = &host;
                crate::multi::run_ranks_parallel(n_offload, |i| {
                    ranks[i + 1].upload(dsts_on_offload[i].as_ref(), bytes)
                })
            }
        }
    }
}

/// Export one `dma-buf` buffer on rank 0 and import it on every offload rank `1..world`, trying
/// `DeviceLocal` first and falling back to `HostSysmem`. Uses [`p2p_export_and_import_pair`]
/// directly for the common 2-rank case (`dGPU + iGPU`).
fn try_export_from_primary(ranks: &[VulkanBackend], bytes: usize) -> Result<PrimaryExport> {
    let w = ranks.len();
    if w == 2 {
        return match p2p_export_and_import_pair(&ranks[0], &ranks[1], bytes, P2pHandleType::DmaBuf)?
        {
            P2pPairOutcome::DirectVram { export, imported } => {
                Ok((Box::new(export), vec![imported], P2pPlacement::DeviceLocal))
            }
            P2pPairOutcome::SharedSysmemDmaBuf {
                export, imported, ..
            } => Ok((Box::new(export), vec![imported], P2pPlacement::HostSysmem)),
        };
    }
    if !ranks.iter().all(|b| b.p2p_supported(P2pHandleType::DmaBuf)) {
        return Err(be("ep: not all ranks support dma-buf external memory"));
    }
    let try_placement = |placement: P2pPlacement| -> Result<ExportAndImports> {
        let export = ranks[0].p2p_export_with_placement(bytes, P2pHandleType::DmaBuf, placement)?;
        let mut imported = Vec::with_capacity(w - 1);
        for (i, rank) in ranks[1..].iter().enumerate() {
            match rank.p2p_import(&export) {
                Ok(buf) => imported.push(buf),
                Err(e) => {
                    drop(imported);
                    drop(export);
                    return Err(be(format!(
                        "p2p_import({placement:?}) rank0->rank{} rejected: {e}",
                        i + 1
                    )));
                }
            }
        }
        Ok((Box::new(export), imported))
    };
    match try_placement(P2pPlacement::DeviceLocal) {
        Ok((export, imported)) => Ok((export, imported, P2pPlacement::DeviceLocal)),
        Err(vram_err) => match try_placement(P2pPlacement::HostSysmem) {
            Ok((export, imported)) => Ok((export, imported, P2pPlacement::HostSysmem)),
            Err(sysmem_err) => Err(be(format!(
                "{vram_err}; shared sysmem dma-buf fallback also failed: {sysmem_err}"
            ))),
        },
    }
}

/// Transport that reduces partial `[m, hidden]` f32 MoE outputs from offload ranks `1..world`
/// into rank 0's `dst` buffer (no broadcast back to offload ranks).
struct ReduceToPrimary {
    bytes: usize,
    elems: usize,
    mode: ReduceToPrimaryMode,
    /// Per-offload-rank (`r - 1`) scratch buffers on rank 0 for gathering peer partials before
    /// ascending rank-order f32 addition into rank 0's `dst`.
    scratches: Vec<Box<dyn Buffer>>,
    lock: Mutex<()>,
}

enum ReduceToPrimaryMode {
    /// No offload ranks (`world == 1`).
    SingleRank,
    /// Host-less `dma-buf` P2P: each offload rank `r` exports its own buffer and rank 0 imports
    /// it. `imported` is declared BEFORE `exports` so imported aliases drop before exports.
    P2p {
        imported: Vec<Box<dyn Buffer>>,
        exports: Vec<P2pExport>,
    },
    /// Host-bounce fallback: download partials from offload ranks in parallel, upload to rank 0's
    /// scratches, and sum on rank 0.
    Host { host_bufs: Vec<Mutex<Vec<u8>>> },
}

impl ReduceToPrimary {
    fn new(
        ranks: &[VulkanBackend],
        bytes: usize,
        dtype: DType,
        try_p2p: bool,
    ) -> Result<(Self, bool)> {
        let elems = crate::tp_allreduce::allreduce_elems(bytes, dtype)?;
        let w = ranks.len();
        if w <= 1 {
            return Ok((
                Self {
                    bytes,
                    elems,
                    mode: ReduceToPrimaryMode::SingleRank,
                    scratches: Vec::new(),
                    lock: Mutex::new(()),
                },
                try_p2p,
            ));
        }
        let n_offload = w - 1;
        let mut scratches = Vec::with_capacity(n_offload);
        for _ in 0..n_offload {
            scratches.push(ranks[0].alloc(bytes, BufferUsage::Activations)?);
        }

        if try_p2p {
            let mut exports = Vec::with_capacity(n_offload);
            let mut imported = Vec::with_capacity(n_offload);
            let mut p2p_err: Option<String> = None;
            for (i, offload_rank) in ranks[1..].iter().enumerate() {
                match p2p_export_and_import_pair(
                    offload_rank,
                    &ranks[0],
                    bytes,
                    P2pHandleType::DmaBuf,
                ) {
                    Ok(P2pPairOutcome::DirectVram {
                        export,
                        imported: imp,
                    }) => {
                        exports.push(export);
                        imported.push(imp);
                    }
                    Ok(P2pPairOutcome::SharedSysmemDmaBuf {
                        export,
                        imported: imp,
                        ..
                    }) => {
                        exports.push(export);
                        imported.push(imp);
                    }
                    Err(e) => {
                        imported.clear();
                        exports.clear();
                        p2p_err = Some(format!("rank{}->rank0: {e}", i + 1));
                        break;
                    }
                }
            }
            if let Some(err) = p2p_err {
                tracing::warn!(
                    "ep primary-offload reduce: P2P unavailable ({err}); using host-bounce"
                );
            } else {
                tracing::info!(
                    "ep primary-offload reduce: {n_offload} offload rank(s) -> rank 0, {bytes} \
                     bytes (dma-buf P2P)"
                );
                return Ok((
                    Self {
                        bytes,
                        elems,
                        mode: ReduceToPrimaryMode::P2p { imported, exports },
                        scratches,
                        lock: Mutex::new(()),
                    },
                    true,
                ));
            }
        }

        Ok((
            Self {
                bytes,
                elems,
                mode: ReduceToPrimaryMode::Host {
                    host_bufs: (0..n_offload)
                        .map(|_| Mutex::new(vec![0u8; bytes]))
                        .collect(),
                },
                scratches,
                lock: Mutex::new(()),
            },
            false,
        ))
    }

    fn reduce_into_primary(
        &self,
        ranks: &[VulkanBackend],
        dst_on_0: &dyn Buffer,
        partials_on_offload: &[Box<dyn Buffer>],
        elems: usize,
    ) -> Result<()> {
        let _guard = self
            .lock
            .lock()
            .expect("ep reduce-to-primary lock poisoned");
        if elems != self.elems {
            return Err(be(format!(
                "ep primary-offload reduce: live elems {elems} != transport elems {}",
                self.elems
            )));
        }
        let n_offload = ranks.len().saturating_sub(1);
        if n_offload == 0 {
            return Ok(());
        }
        if partials_on_offload.len() != n_offload {
            return Err(be(format!(
                "ep primary-offload reduce: partial count {} != offload rank count {n_offload}",
                partials_on_offload.len()
            )));
        }
        match &self.mode {
            ReduceToPrimaryMode::SingleRank => Ok(()),
            ReduceToPrimaryMode::P2p { imported, exports } => {
                crate::multi::run_ranks_parallel(n_offload, |i| {
                    ranks[i + 1].p2p_publish_copy(
                        partials_on_offload[i].as_ref(),
                        exports[i].buffer(),
                        self.bytes,
                    )
                })?;
                let copies: Vec<(&dyn Buffer, &dyn Buffer, usize)> = (0..n_offload)
                    .map(|i| (imported[i].as_ref(), self.scratches[i].as_ref(), self.bytes))
                    .collect();
                ranks[0].tp_gather_and_reduce(&copies, dst_on_0, elems, AllReduceDType::F32)
            }
            ReduceToPrimaryMode::Host { host_bufs } => {
                crate::multi::run_ranks_parallel(n_offload, |i| {
                    let mut buf = host_bufs[i].lock().expect("ep reduce host buf poisoned");
                    ranks[i + 1].download(partials_on_offload[i].as_ref(), &mut buf)
                })?;
                for i in 0..n_offload {
                    let buf = host_bufs[i].lock().expect("ep reduce host buf poisoned");
                    ranks[0].upload(self.scratches[i].as_ref(), &buf)?;
                }
                let scratch_refs: Vec<&dyn Buffer> =
                    self.scratches.iter().map(|b| b.as_ref()).collect();
                ranks[0].tp_reduce_scratches(&scratch_refs, dst_on_0, elems, AllReduceDType::F32)
            }
        }
    }
}

/// Bounded MRU cache of primary-offload dispatch and reduce transports with a session-level P2P
/// availability latch (so once P2P is rejected on one boundary size, later shapes skip re-probing).
pub(super) struct PrimaryOffloadCache {
    p2p_enabled: AtomicBool,
    dispatch: Mutex<Vec<(usize, Arc<DispatchTransport>)>>,
    reduce: Mutex<Vec<ReduceCacheEntry>>,
}

impl PrimaryOffloadCache {
    pub(super) fn new(use_p2p: bool) -> Self {
        Self {
            p2p_enabled: AtomicBool::new(use_p2p),
            dispatch: Mutex::new(Vec::new()),
            reduce: Mutex::new(Vec::new()),
        }
    }

    fn get_or_init_dispatch(
        &self,
        ranks: &[VulkanBackend],
        bytes: usize,
    ) -> Result<Arc<DispatchTransport>> {
        let mut entries = self.dispatch.lock().expect("ep dispatch cache poisoned");
        if let Some(idx) = entries.iter().position(|(k, _)| *k == bytes) {
            entries[..=idx].rotate_right(1);
            return Ok(Arc::clone(&entries[0].1));
        }
        let try_p2p = self.p2p_enabled.load(Ordering::Relaxed);
        let (transport, p2p_ok) = DispatchTransport::new(ranks, bytes, try_p2p)?;
        if try_p2p && !p2p_ok {
            self.p2p_enabled.store(false, Ordering::Relaxed);
        }
        let arc = Arc::new(transport);
        entries.insert(0, (bytes, Arc::clone(&arc)));
        if entries.len() > PRIMARY_OFFLOAD_CACHE_CAPACITY {
            entries.pop();
        }
        Ok(arc)
    }

    fn get_or_init_reduce(
        &self,
        ranks: &[VulkanBackend],
        bytes: usize,
        dtype: DType,
    ) -> Result<Arc<ReduceToPrimary>> {
        let key = (bytes, dtype);
        let mut entries = self.reduce.lock().expect("ep reduce cache poisoned");
        if let Some(idx) = entries.iter().position(|(k, _)| *k == key) {
            entries[..=idx].rotate_right(1);
            return Ok(Arc::clone(&entries[0].1));
        }
        let try_p2p = self.p2p_enabled.load(Ordering::Relaxed);
        let (transport, p2p_ok) = ReduceToPrimary::new(ranks, bytes, dtype, try_p2p)?;
        if try_p2p && !p2p_ok {
            self.p2p_enabled.store(false, Ordering::Relaxed);
        }
        let arc = Arc::new(transport);
        entries.insert(0, (key, Arc::clone(&arc)));
        if entries.len() > PRIMARY_OFFLOAD_CACHE_CAPACITY {
            entries.pop();
        }
        Ok(arc)
    }
}

/// One segment descriptor emitted by [`lower_ep_primary_offload`].
#[derive(Debug, PartialEq, Eq)]
pub(super) enum PrimarySegmentSpec {
    /// Non-MoE ops `[lo..hi)` executed ONLY on rank 0.
    PrimaryOnly { lo: usize, hi: usize },
    /// Single `Op::MoeFfn` at `op_idx` executed across all ranks in parallel, with `inputs`
    /// dispatched from rank 0 -> offload ranks `1..world` before execution and `dst` partials
    /// reduced from offload ranks `1..world` -> rank 0 after execution.
    Moe {
        op_idx: usize,
        moe_idx: usize,
        inputs: Vec<TensorId>,
        dst: TensorId,
    },
}

/// Pure (device-free) result of lowering a graph for `PrimaryOffload` EP.
pub(super) struct LoweredPrimaryOffload {
    pub(super) lowered: Graph,
    /// Rank 0's lowered graph (full model ops, rank 0's shrunk expert banks + `ep_band`).
    pub(super) primary_graph: Graph,
    /// Per-MoE-layer, per-offload-rank (`offload_segments[moe_idx][r - 1]`) single-op `Graph`
    /// containing ONLY that layer's `Op::MoeFfn` (zero attention/KV/norm/LM-head ops).
    pub(super) offload_segments: Vec<Vec<Graph>>,
    pub(super) segments: Vec<PrimarySegmentSpec>,
    /// `Internal` tensors crossing segment cuts on rank 0 (allocated persistently on rank 0 only).
    pub(super) primary_boundary: Vec<TensorId>,
    /// Distinct MoE input tensors (excluding `dst` when aliased) needing offload-rank receive
    /// buffers.
    pub(super) offload_input_tids: Vec<TensorId>,
    pub(super) reduce_bytes: usize,
    pub(super) reduce_dtype: DType,
}

/// Pure (device-free) graph lowering for `PrimaryOffload` EP:
/// - Rank 0 executes all non-MoE segments (`PrimaryOnly`) and its band of every `Op::MoeFfn`.
/// - Offload ranks `1..world` compile ONLY one single-op `Op::MoeFfn` graph per MoE layer — zero
///   attention, zero KV, zero norms, zero dense layers, zero embeddings, zero LM head.
pub(super) fn lower_ep_primary_offload(
    full: &Graph,
    bands: &[(usize, usize)],
) -> Result<LoweredPrimaryOffload> {
    let expected_n_expert = validate_ep_bands(bands, bands.len())?;
    let n_ops = full.ops.len();
    let mut lowered = full.clone();
    let per_expert_numel = collect_moe_bank_info(full, expected_n_expert)?;

    // ── cut before AND after every Op::MoeFfn so rank 0 finishes producing `x` before dispatch
    //    and all ranks run Op::MoeFfn concurrently ──────────────────────────────────────────────
    let mut segments: Vec<PrimarySegmentSpec> = Vec::new();
    let mut rank0_bounds: Vec<usize> = Vec::new();
    let mut boundary_set: HashSet<TensorId> = HashSet::new();
    let mut primary_boundary: Vec<TensorId> = Vec::new();
    let mut offload_input_set: HashSet<TensorId> = HashSet::new();
    let mut offload_input_tids: Vec<TensorId> = Vec::new();
    let mut reduce_sizes: Vec<usize> = Vec::new();
    let mut reduce_dtypes: Vec<DType> = Vec::new();
    let mut lo = 0usize;
    let mut moe_idx = 0usize;

    for (i, op) in full.ops.iter().enumerate() {
        if let Op::MoeFfn {
            x,
            router_x,
            expert_ids,
            dst,
            ..
        } = *op
        {
            if lo < i {
                segments.push(PrimarySegmentSpec::PrimaryOnly { lo, hi: i });
                rank0_bounds.push(i);
            }
            let mut inputs = vec![x];
            if router_x != x {
                inputs.push(router_x);
            }
            if let Some(eids) = expert_ids
                && !inputs.contains(&eids)
            {
                inputs.push(eids);
            }
            for &inp in &inputs {
                if inp != dst && offload_input_set.insert(inp) {
                    offload_input_tids.push(inp);
                }
            }
            match lowered.tensors[dst.0 as usize].kind {
                TensorKind::Internal => {
                    if boundary_set.insert(dst) {
                        primary_boundary.push(dst);
                    }
                }
                TensorKind::Input | TensorKind::Output => {}
                TensorKind::Weight => {
                    return Err(be(format!(
                        "ep: MoE boundary tensor {} cannot have TensorKind::Weight",
                        dst.0
                    )));
                }
            }
            let desc = lowered.desc(dst);
            reduce_dtypes.push(desc.dtype);
            reduce_sizes.push(desc.numel() * crate::tp_allreduce::dtype_bytes(desc.dtype));
            segments.push(PrimarySegmentSpec::Moe {
                op_idx: i,
                moe_idx,
                inputs,
                dst,
            });
            moe_idx += 1;
            rank0_bounds.push(i + 1);
            lo = i + 1;
        }
    }
    if lo < n_ops {
        segments.push(PrimarySegmentSpec::PrimaryOnly { lo, hi: n_ops });
        rank0_bounds.push(n_ops);
    }

    // ── promote any Internal tensor crossing a cut on rank 0 to TensorKind::Input ────────────
    let mut earlier: HashSet<TensorId> = HashSet::new();
    let mut seg_lo = 0usize;
    for &hi in &rank0_bounds {
        let mut here: HashSet<TensorId> = HashSet::new();
        for op in &lowered.ops[seg_lo..hi] {
            let (reads, writes) = op.io();
            for t in reads {
                if lowered.tensors[t.0 as usize].kind == TensorKind::Internal
                    && !here.contains(&t)
                    && earlier.contains(&t)
                    && boundary_set.insert(t)
                {
                    primary_boundary.push(t);
                }
            }
            here.extend(writes);
        }
        earlier.extend(here);
        seg_lo = hi;
    }
    for &tid in &primary_boundary {
        lowered.tensors[tid.0 as usize].kind = TensorKind::Input;
    }
    crate::multi::refuse_scratch_across_cuts(&lowered, &rank0_bounds, "INFR_EXPERT_PARALLEL")?;

    let reduce_bytes = crate::tp_allreduce::uniform_boundary_bytes(&reduce_sizes)?;
    let reduce_dtype = crate::tp_allreduce::uniform_boundary_dtype(&reduce_dtypes)?;

    // ── build rank 0's lowered graph (full model, rank 0's shrunk expert banks + ep_band) ────
    let mut primary_graph = lowered.clone();
    let (p_start, p_count) = bands[0];
    for &(tid, per_exp, dtype) in &per_expert_numel {
        primary_graph.tensors[tid.0 as usize].desc =
            TensorDesc::new(vec![per_exp * p_count], dtype);
    }
    for op in &mut primary_graph.ops {
        if let Op::MoeFfn { ep_band, .. } = op {
            *ep_band = Some((p_start as u32, p_count as u32));
        }
    }

    // ── build offload ranks' single-op Op::MoeFfn graphs (ZERO non-MoE ops on offload ranks) ─
    let n_offload = bands.len().saturating_sub(1);
    let mut offload_bases: Vec<Graph> = Vec::with_capacity(n_offload);
    for &(start, count) in &bands[1..] {
        let mut rg = lowered.clone();
        for &(tid, per_exp, dtype) in &per_expert_numel {
            rg.tensors[tid.0 as usize].desc = TensorDesc::new(vec![per_exp * count], dtype);
        }
        for op in &mut rg.ops {
            if let Op::MoeFfn { ep_band, .. } = op {
                *ep_band = Some((start as u32, count as u32));
            }
        }
        offload_bases.push(rg);
    }

    let mut offload_segments: Vec<Vec<Graph>> = Vec::with_capacity(moe_idx);
    for spec in &segments {
        if let PrimarySegmentSpec::Moe { op_idx, .. } = *spec {
            let mut per_offload = Vec::with_capacity(n_offload);
            for base in &offload_bases {
                per_offload.push(crate::multi::segment(base, op_idx..op_idx + 1));
            }
            offload_segments.push(per_offload);
        }
    }

    Ok(LoweredPrimaryOffload {
        lowered,
        primary_graph,
        offload_segments,
        segments,
        primary_boundary,
        offload_input_tids,
        reduce_bytes,
        reduce_dtype,
    })
}

impl ExpertParallelBackend {
    /// Lower and compile `full` in `PrimaryOffload` mode: rank 0 compiles every segment, while
    /// offload ranks `1..world` compile ONLY single-op `Op::MoeFfn` segments.
    pub(super) fn prepare_primary_offload(&self, full: &Graph) -> Result<PreparedPrimaryOffload> {
        let w = self.world();
        let n_offload = w.saturating_sub(1);
        let LoweredPrimaryOffload {
            lowered,
            primary_graph,
            offload_segments,
            segments: seg_specs,
            primary_boundary,
            offload_input_tids,
            reduce_bytes,
            reduce_dtype,
        } = lower_ep_primary_offload(full, &self.bands)?;

        let mut segments = Vec::with_capacity(seg_specs.len());
        for spec in seg_specs {
            match spec {
                PrimarySegmentSpec::PrimaryOnly { lo, hi } => {
                    let mut needed: HashSet<TensorId> = HashSet::new();
                    for op in &lowered.ops[lo..hi] {
                        let (rd, wr) = op.io();
                        needed.extend(rd);
                        needed.extend(wr);
                    }
                    let pos_dep = lowered.ops[lo..hi]
                        .iter()
                        .any(crate::multi::op_is_position_dependent);
                    let sub = crate::multi::segment(&primary_graph, lo..hi);
                    let plan = self.ranks[0].compile(&sub)?;
                    segments.push(PrimarySegment::PrimaryOnly {
                        plan,
                        needed: needed.into_iter().collect(),
                        pos_dep,
                    });
                }
                PrimarySegmentSpec::Moe {
                    op_idx,
                    moe_idx,
                    inputs,
                    dst,
                } => {
                    let (rd, wr) = lowered.ops[op_idx].io();
                    let mut needed_set: HashSet<TensorId> = HashSet::new();
                    needed_set.extend(rd);
                    needed_set.extend(wr);

                    let mut plans = Vec::with_capacity(w);
                    let sub0 = crate::multi::segment(&primary_graph, op_idx..op_idx + 1);
                    plans.push(self.ranks[0].compile(&sub0)?);
                    for (i, rank) in self.ranks[1..].iter().enumerate() {
                        plans.push(rank.compile(&offload_segments[moe_idx][i])?);
                    }

                    let mut dispatch_inputs = Vec::with_capacity(inputs.len());
                    for tid in inputs {
                        let desc = lowered.desc(tid);
                        let bytes = desc.numel() * crate::tp_allreduce::dtype_bytes(desc.dtype);
                        let transport = self
                            .primary_offload_cache
                            .get_or_init_dispatch(&self.ranks, bytes)?;
                        dispatch_inputs.push((tid, transport));
                    }

                    segments.push(PrimarySegment::Moe {
                        plans,
                        needed: needed_set.into_iter().collect(),
                        dispatch_inputs,
                        dst,
                    });
                }
            }
        }

        // Persistent rank-0-only boundary buffers for `Internal` tensors crossing cuts on rank 0.
        let mut primary_boundary_bufs: HashMap<TensorId, Box<dyn Buffer>> = HashMap::new();
        for tid in primary_boundary {
            let desc = lowered.desc(tid);
            let bytes = desc.numel() * crate::tp_allreduce::dtype_bytes(desc.dtype);
            primary_boundary_bufs
                .insert(tid, self.ranks[0].alloc(bytes, BufferUsage::Activations)?);
        }

        // Reusable offload-rank receive buffers for dispatched MoE inputs and partial `dst`.
        let mut offload_inputs: HashMap<TensorId, Vec<Box<dyn Buffer>>> = HashMap::new();
        if n_offload > 0 {
            for tid in offload_input_tids {
                let desc = lowered.desc(tid);
                let bytes = desc.numel() * crate::tp_allreduce::dtype_bytes(desc.dtype);
                let mut bufs = Vec::with_capacity(n_offload);
                for rank in &self.ranks[1..] {
                    bufs.push(rank.alloc(bytes, BufferUsage::Activations)?);
                }
                offload_inputs.insert(tid, bufs);
            }
        }
        let mut offload_dst = Vec::with_capacity(n_offload);
        for rank in &self.ranks[1..] {
            offload_dst.push(rank.alloc(reduce_bytes, BufferUsage::Activations)?);
        }

        let reduce = self.primary_offload_cache.get_or_init_reduce(
            &self.ranks,
            reduce_bytes,
            reduce_dtype,
        )?;
        Ok(PreparedPrimaryOffload {
            lowered,
            segments,
            primary_boundary: primary_boundary_bufs,
            offload_inputs,
            offload_dst,
            reduce,
        })
    }

    pub(super) fn execute_primary_offload(
        &self,
        prep: &PreparedPrimaryOffload,
        bindings: &Bindings,
    ) -> Result<()> {
        let w = self.world();
        let rank0_buf = |t: TensorId| -> Result<Option<&dyn Buffer>> {
            if let Some(b) = prep.primary_boundary.get(&t) {
                return Ok(Some(b.as_ref()));
            }
            match bindings.get(t) {
                Some(b) => Ok(Some(as_ep(b)?.on(0)?)),
                None => Ok(None),
            }
        };

        for seg in &prep.segments {
            match seg {
                PrimarySegment::PrimaryOnly { plan, needed, .. } => {
                    let mut sub = Bindings::new();
                    for &t in needed {
                        if let Some(buf) = rank0_buf(t)? {
                            sub.bind(t, buf);
                        }
                    }
                    self.ranks[0].execute(plan.as_ref(), &sub)?;
                }
                PrimarySegment::Moe {
                    plans,
                    needed,
                    dispatch_inputs,
                    dst,
                } => {
                    // 1. Dispatch `[m, hidden]` MoE input(s) from rank 0 -> offload ranks `1..W`.
                    if w > 1 {
                        for (tid, transport) in dispatch_inputs {
                            let src0 = rank0_buf(*tid)?.ok_or_else(|| {
                                be(format!(
                                    "ep primary-offload: MoE input tensor {} is not bound on \
                                     rank 0",
                                    tid.0
                                ))
                            })?;
                            let dsts = if tid == dst {
                                &prep.offload_dst
                            } else {
                                prep.offload_inputs.get(tid).ok_or_else(|| {
                                    be(format!(
                                        "ep primary-offload: missing offload input buffer for \
                                         tensor {}",
                                        tid.0
                                    ))
                                })?
                            };
                            transport.dispatch(&self.ranks, src0, dsts)?;
                        }
                    }

                    // 2. Run rank 0's MoE and every offload rank's MoE concurrently.
                    crate::multi::run_ranks_parallel(w, |r| {
                        let mut sub = Bindings::new();
                        if r == 0 {
                            for &t in needed {
                                if let Some(buf) = rank0_buf(t)? {
                                    sub.bind(t, buf);
                                }
                            }
                        } else {
                            let oi = r - 1;
                            for &t in needed {
                                if t == *dst {
                                    sub.bind(t, prep.offload_dst[oi].as_ref());
                                } else if let Some(in_bufs) = prep.offload_inputs.get(&t) {
                                    sub.bind(t, in_bufs[oi].as_ref());
                                } else if let Some(buf) = bindings.get(t) {
                                    sub.bind(t, as_ep(buf)?.on(r)?);
                                }
                            }
                        }
                        self.ranks[r].execute(plans[r].as_ref(), &sub)
                    })?;

                    // 3. Reduce offload ranks' partial `[m, hidden]` outputs into rank 0's `dst`.
                    if w > 1 {
                        let dst0 = rank0_buf(*dst)?.ok_or_else(|| {
                            be(format!(
                                "ep primary-offload: MoE dst tensor {} is not bound on rank 0",
                                dst.0
                            ))
                        })?;
                        let elems = prep.lowered.desc(*dst).numel();
                        prep.reduce.reduce_into_primary(
                            &self.ranks,
                            dst0,
                            &prep.offload_dst,
                            elems,
                        )?;
                    }
                }
            }
        }
        Ok(())
    }
}
