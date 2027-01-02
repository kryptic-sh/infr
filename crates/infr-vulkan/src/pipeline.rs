//! Pipeline (layer-split) multi-GPU: run ONE model's transformer layers split across several
//! physical Vulkan devices so a model too big for one device's VRAM can run, handing the hidden
//! state across the device boundary.
//!
//! # What this is
//!
//! [`PipelineBackend`] implements [`infr_core::backend::Backend`] by owning N real
//! [`VulkanBackend`]s (one per physical device) and transparently SPLITTING each compiled graph by
//! layer: layers `[0..k)` run on device A, `[k..N)` on device B (generalized to a device list).
//! Weights and KV for a layer live on the device that runs it; the residual hidden state is handed
//! device A→B at the split (host-less P2P over dma-buf when available, host-bounce otherwise). The
//! model runner (`generate_dense_backend`) is UNCHANGED — it drives this exactly like a single
//! backend; the split is invisible above the `Backend` seam.
//!
//! # How placement works (no runner change)
//!
//! * **Weights** are placed by tensor NAME through a device-aware binder the caller builds (see
//!   `infr_llama::seam::pipeline_binder`): `blk.{l}.*` → device of layer `l`, `output*`/final norm
//!   → last device. Each returns a single-device [`PipelineBuffer`], so an op that reads it is
//!   pinned to that device.
//! * **KV** (`alloc_kv(bytes, layer)`) is placed directly on `layer_device[layer]` by layer index,
//!   so multiple KV sets (slot forks, recurrent checkpoints, depth snapshots) place every layer's
//!   cache on its owning stage regardless of allocation order. Layer-less `alloc(KvCache)` /
//!   `alloc_uninit(KvCache)` is refused when the world has more than one device.
//! * **IO** — the host-embedded `hidden` residual, `positions`, the rope table, the weightless
//!   ones-vectors (`Staging`/`Weights`/`Activations`) — is REPLICATED to every device (each device
//!   reads its own copy). The residual is the one replicated buffer the ops WRITE, so it is the
//!   cut tensor handed across at each boundary; read-only replicas (positions/rope) need no handoff.
//! * **Logits** (`alloc(Readback)`) live on the last device (the LM head runs there); the runner's
//!   `download(logits)` reads that device.
//!
//! At [`PipelineBackend::execute`] each op's device is INFERRED from the device its bound
//! weight/KV operands live on (ground truth, no layer-label heuristics); pure activation ops
//! (residual `Add`, `Copy`, `Scale`) inherit the previous op's device. The ops partition into
//! contiguous per-device segments; each segment is compiled + run on its device, and the cut
//! tensor(s) are transferred between segments with a host-fence sync.
//!
//! # Scope (v1, correctness-first)
//!
//! `capabilities()` keeps GPU-resident decode replay, GPU sampling, penalties, and argmax ON
//! (stage-local replay per device; logits and sampled ids live on the last stage). Only
//! `embed_gather` stays OFF because `device_for_weight` places `token_embd*` on the last device
//! for tied LM heads and `use_ids` turns `hidden` into an `Internal` tensor (requiring a separate
//! binder/handoff slice). Dense attention models only; MoE-paged / dense-streaming are disabled.
//! The split output is BIT-IDENTICAL to the same model run single-device: identical ops, identical
//! per-device kernels (the same [`VulkanBackend`] code on each device), only the boundary residual
//! crosses via a value-preserving copy.

use std::collections::HashMap;
use std::sync::Mutex;
use std::sync::atomic::{AtomicBool, Ordering};

use infr_core::backend::{Backend, Bindings, Buffer, BufferUsage, Capabilities, Plan};
use infr_core::error::Result;
use infr_core::graph::Graph;
use infr_core::tensor::{DType, TensorId};

use crate::{P2pHandleType, P2pPairOutcome, VulkanBackend, be, p2p_export_and_import_pair};

/// A buffer owned by a [`PipelineBackend`]: either resident on ONE device (weights, KV, logits) or
/// REPLICATED across every device (the residual, positions, rope table, ones-vectors). The inner
/// buffers are real `VkBuffer`s — the executor always unwraps to the per-device inner buffer before
/// handing anything to a sub-backend (a `PipelineBuffer` must never reach `VulkanBackend`'s own
/// methods, which downcast to `VkBuffer`).
pub struct PipelineBuffer {
    /// `Single(dev)` ⇒ `bufs` has one entry, resident on device `dev`. `None` ⇒ `bufs[i]` is the
    /// replica on device `i` (len == number of devices).
    device: Option<usize>,
    bufs: Vec<Box<dyn Buffer>>,
}

impl PipelineBuffer {
    /// A single-device buffer (weights/KV/logits).
    pub fn single(device: usize, buf: Box<dyn Buffer>) -> Box<dyn Buffer> {
        Box::new(Self {
            device: Some(device),
            bufs: vec![buf],
        })
    }

    /// The inner buffer as seen on device `dev`: the sole buffer for a single-device handle (must
    /// match `dev`), else the `dev`-th replica.
    fn on(&self, dev: usize) -> Result<&dyn Buffer> {
        match self.device {
            Some(d) => {
                if d != dev {
                    return Err(be(format!(
                        "pipeline: a device-{d} buffer is needed on device {dev} \
                         (cross-device operand that is not a handoff tensor)"
                    )));
                }
                Ok(self.bufs[0].as_ref())
            }
            None => self
                .bufs
                .get(dev)
                .map(|b| b.as_ref())
                .ok_or_else(|| be(format!("pipeline: no replica for device {dev}"))),
        }
    }

    /// The single resident device, or `None` for a replicated (device-agnostic) buffer.
    fn single_device(&self) -> Option<usize> {
        self.device
    }

    fn is_replicated(&self) -> bool {
        self.device.is_none()
    }
}

impl Buffer for PipelineBuffer {
    fn len_bytes(&self) -> usize {
        self.bufs[0].len_bytes()
    }
    fn as_any(&self) -> &dyn std::any::Any {
        self
    }
    fn device_addr(&self) -> Option<u64> {
        // Only single-device buffers carry a BDA (weights/KV); a replica set has no single address.
        match self.device {
            Some(_) => self.bufs[0].device_addr(),
            None => None,
        }
    }
}

/// Downcast a `&dyn Buffer` bound by the runner to the pipeline's own wrapper.
fn as_pipe(buf: &dyn Buffer) -> Result<&PipelineBuffer> {
    buf.as_any()
        .downcast_ref::<PipelineBuffer>()
        .ok_or_else(|| be("pipeline: a buffer bound to a PipelineBackend was not a PipelineBuffer"))
}

/// For each tensor, the device index of the LAST op (in graph order) that wrote it, given each
/// op paired with the device it runs on. The residual handoff must copy a cut tensor from the
/// device that ACTUALLY last wrote it — not blindly from the previous segment's device — so a
/// replicated op-written tensor that was produced, then skipped a segment, is handed off from its
/// true producer (else the consumer reads stale bytes on that device's replica).
fn last_writer_devices<'a>(
    ops: impl IntoIterator<Item = (&'a infr_core::graph::Op, usize)>,
) -> HashMap<TensorId, usize> {
    let mut m = HashMap::new();
    for (op, dev) in ops {
        op.visit_io(
            |_| {},
            |t| {
                m.insert(t, dev);
            },
        );
    }
    m
}

/// The residual-handoff transport between two devices. Built once (per plan boundary) and reused
/// every step: the tiny `[tokens × n_embd]` residual is copied producer→consumer here.
enum Handoff {
    /// Host-less P2P: `export` is an exportable buffer on the PRODUCER (`DeviceLocal` VRAM or
    /// `HostSysmem` shared system memory); `imported` aliases it on the CONSUMER. Declared BEFORE
    /// `export` so imported aliases drop before the underlying exported memory and fd. Each step
    /// copies producer-replica → export, then imported → consumer-replica, byte-for-byte. Boxed:
    /// an export holds a whole `VkBuffer`, far larger than the host variant.
    P2p {
        imported: Box<dyn Buffer>,
        export: Box<crate::P2pExport>,
    },
    /// Host-bounce fallback: producer→host RAM→consumer.
    Host { scratch: Mutex<Vec<u8>> },
}

/// One contiguous run of ops assigned to a single device, plus the boundary handoff INTO it.
struct Segment {
    device: usize,
    plan: Box<dyn Plan>,
    /// Tensors this segment's ops read or write, deduplicated, bound on this device per execute.
    needed: Vec<TensorId>,
    /// Cut tensors to hand off into this segment before running: `(tensor, producer_device,
    /// handoff)`. `producer_device` is the device that LAST wrote the tensor (its true source), not
    /// necessarily the immediately-previous segment's device.
    cut: Vec<(TensorId, usize, Handoff)>,
    /// Whether this segment contains any position-dependent op (so a `replay_only` decode plan
    /// requires this stage's sub-plan to be `decode_replay_ready`).
    pos_dep: bool,
}

/// The compiled + partitioned form of a graph, cached in the plan on first execute (bindings — and
/// thus each operand's device — are known only then).
struct Prepared {
    segments: Vec<Segment>,
}

/// A [`PipelineBackend`] plan: the graph, plus the lazily-built `Prepared` partition.
pub struct PipelinePlan {
    graph: Graph,
    prepared: Mutex<Option<Prepared>>,
}

impl Plan for PipelinePlan {
    fn as_any(&self) -> &dyn std::any::Any {
        self
    }
}

/// Session-level P2P availability latch shared across [`PipelineBackend`] plans and shapes.
///
/// Starts as the caller's `use_p2p` preference. Once a cross-device P2P export/import fails,
/// [`get_or_fallback`](Self::get_or_fallback) latches P2P off for the rest of the session so
/// subsequent plans and shapes skip re-probing and go straight to host-bounce without repeating
/// the warning.
struct P2pLatch(AtomicBool);

impl P2pLatch {
    fn new(use_p2p: bool) -> Self {
        Self(AtomicBool::new(use_p2p))
    }

    fn get_or_fallback<T>(
        &self,
        supported: bool,
        try_p2p: impl FnOnce() -> Option<T>,
        host_fallback: impl FnOnce() -> T,
    ) -> T {
        if supported && self.0.load(Ordering::Relaxed) {
            if let Some(p2p) = try_p2p() {
                return p2p;
            }
            self.0.store(false, Ordering::Relaxed);
        }
        host_fallback()
    }
}

/// Multi-device pipeline (layer-split) backend. Owns N real Vulkan devices and a per-layer device
/// assignment; presents one [`Backend`] to the runner.
pub struct PipelineBackend {
    backends: Vec<VulkanBackend>,
    /// `layer_device[l]` = the device index that runs layer `l`. Non-decreasing (a forward
    /// pipeline crosses each device boundary once).
    layer_device: Vec<usize>,
    /// Handoff transport preference + session latch: tries P2P (dma-buf) when requested and
    /// latches off on the first export/import failure so later plans go straight to host-bounce.
    p2p_latch: P2pLatch,
}

/// Resolve the device index for a `KvCache` allocation belonging to `layer`.
///
/// Refuses any `layer >= layer_device.len()` so an out-of-range layer index never silently lands
/// on the last stage and fails later as a cross-device operand.
fn kv_device_for_layer(layer_device: &[usize], layer: usize) -> Result<usize> {
    layer_device.get(layer).copied().ok_or_else(|| {
        be(format!(
            "pipeline: alloc_kv layer {layer} out of range (pipeline has {} layers)",
            layer_device.len()
        ))
    })
}

/// Resolve the device index for a layer-less `alloc(_, BufferUsage::KvCache)` or `alloc_uninit`.
/// A one-device world has only device 0; across multiple devices a KV allocation without a layer
/// index cannot say which stage owns it and is refused (callers must use [`Backend::alloc_kv`]).
fn unlayered_kv_device(n_backends: usize) -> Result<usize> {
    if n_backends > 1 {
        return Err(be(
            "pipeline: BufferUsage::KvCache allocation requires a layer index across multiple \
             devices — use Backend::alloc_kv(bytes, layer)",
        ));
    }
    Ok(0)
}

/// Where a buffer-to-buffer copy (`copy_buffer` / `copy_kv_prefix`) executes: on one shared stage
/// or across every replica. Cross-stage and single-vs-replicated copies are refused.
#[derive(Debug, PartialEq, Eq)]
enum CopyTarget {
    Single(usize),
    Replicated,
}

fn check_copy_target(src: Option<usize>, dst: Option<usize>, op_name: &str) -> Result<CopyTarget> {
    match (src, dst) {
        (Some(sd), Some(dd)) if sd == dd => Ok(CopyTarget::Single(sd)),
        (None, None) => Ok(CopyTarget::Replicated),
        (Some(sd), Some(dd)) => Err(be(format!(
            "pipeline: {op_name} across devices ({sd} -> {dd}) is not supported \
             (cross-device KV copy)"
        ))),
        _ => Err(be(format!(
            "pipeline: {op_name} between a single-device and a replicated buffer is not supported"
        ))),
    }
}

/// Validate [`PipelineBackend::new`]'s device count and layer-to-device map. Pure (no GPU) so
/// every error case — including an empty `layer_device` that would otherwise panic OOB in
/// [`PipelineBackend::layer_device`] — is unit-tested on CPU.
fn validate_pipeline_layout(n_backends: usize, layer_device: &[usize]) -> Result<()> {
    if n_backends == 0 {
        return Err(be("pipeline: needs at least one device"));
    }
    if layer_device.is_empty() {
        return Err(be("pipeline: layer_device must not be empty"));
    }
    if layer_device.iter().any(|&d| d >= n_backends) {
        return Err(be("pipeline: layer_device index out of range"));
    }
    if layer_device.windows(2).any(|w| w[1] < w[0]) {
        return Err(be(
            "pipeline: layer_device must be non-decreasing (forward pipeline)",
        ));
    }
    Ok(())
}

/// Pure (device-free) op-to-device partitioning for a pipeline graph: each op runs on the device
/// of its single-device (weight/KV/readback) operands, or inherits the previous op's device when
/// it touches only replicated/internal tensors (starting at device 0). Rejects cross-device
/// operands within one op, non-monotonic device order, and `Internal` scratch crossing a stage
/// cut. Returns `(op_dev, segment_ends)`.
fn partition_pipeline_ops(
    graph: &Graph,
    tensor_device: impl Fn(TensorId) -> Result<Option<usize>>,
) -> Result<(Vec<usize>, Vec<usize>)> {
    let n_ops = graph.ops.len();
    let mut op_dev = vec![0usize; n_ops];
    let mut cur = 0usize;
    let mut reads: Vec<TensorId> = Vec::new();
    let mut writes: Vec<TensorId> = Vec::new();
    for (i, op) in graph.ops.iter().enumerate() {
        reads.clear();
        writes.clear();
        op.visit_io(|t| reads.push(t), |t| writes.push(t));
        let mut pinned: Option<usize> = None;
        for t in reads.iter().chain(&writes) {
            if let Some(d) = tensor_device(*t)? {
                match pinned {
                    None => pinned = Some(d),
                    Some(p) if p != d => {
                        return Err(be(format!(
                            "pipeline: op {} ({}) reads operands on two devices ({p} and \
                                 {d}) — a weight/KV tensor is misplaced for a layer split",
                            i,
                            op.kind()
                        )));
                    }
                    _ => {}
                }
            }
        }
        if let Some(d) = pinned {
            cur = d;
        }
        op_dev[i] = cur;
    }
    if op_dev.windows(2).any(|w| w[1] < w[0]) {
        return Err(be(
            "pipeline: op device assignment is not monotonic — the graph is not a clean \
             forward layer-split (an op on a later device feeds one on an earlier device)",
        ));
    }
    let ends: Vec<usize> = (1..=n_ops)
        .filter(|&i| i == n_ops || op_dev[i] != op_dev[i - 1])
        .collect();
    crate::multi::refuse_scratch_across_cuts(graph, &ends, "INFR_PIPELINE")?;
    Ok((op_dev, ends))
}

impl PipelineBackend {
    /// Build a pipeline over `backends` with a per-layer device assignment `layer_device` (one
    /// entry per model layer, values indexing `backends`, non-decreasing). `use_p2p` requests the
    /// host-less dma-buf handoff (falls back to host-bounce and latches off for the session on
    /// export/import failure).
    pub fn new(
        backends: Vec<VulkanBackend>,
        layer_device: Vec<usize>,
        use_p2p: bool,
    ) -> Result<Self> {
        validate_pipeline_layout(backends.len(), &layer_device)?;
        Ok(Self {
            backends,
            layer_device,
            p2p_latch: P2pLatch::new(use_p2p),
        })
    }

    /// A balanced N-way split of `n_layer` layers across `backends.len()` devices (device `i` gets
    /// a contiguous, near-equal slice). The natural default when the caller gives no explicit map.
    pub fn balanced_layer_map(n_layer: usize, n_dev: usize) -> Vec<usize> {
        let n_dev = n_dev.max(1);
        (0..n_layer)
            .map(|l| (l * n_dev / n_layer.max(1)).min(n_dev - 1))
            .collect()
    }

    /// The device that runs layer `l`.
    pub fn layer_device(&self, l: usize) -> usize {
        self.layer_device[l.min(self.layer_device.len().saturating_sub(1))]
    }

    /// The last device (holds the final norm + LM head + logits).
    pub fn last_device(&self) -> usize {
        self.backends.len() - 1
    }

    pub fn n_devices(&self) -> usize {
        self.backends.len()
    }

    /// The device a weight named `name` is placed on: `blk.{l}.*` → layer `l`'s device;
    /// `output*` / `token_embd` (the tied LM head) → the last device; anything else → device 0.
    pub fn device_for_weight(&self, name: &str) -> usize {
        if let Some(l) = name
            .strip_prefix("blk.")
            .and_then(|r| r.split('.').next())
            .and_then(|s| s.parse::<usize>().ok())
        {
            return self.layer_device(l);
        }
        if name.starts_with("output") || name.starts_with("token_embd") {
            return self.last_device();
        }
        0
    }

    /// The real backend for device `d` — the binder allocs/uploads a per-layer weight through it.
    pub fn backend(&self, d: usize) -> &VulkanBackend {
        &self.backends[d]
    }

    /// Per-device VRAM/name introspection: `(device_name, index)` for each device, so a caller can
    /// print the placement table and confirm each half landed on its own GPU.
    pub fn device_names(&self) -> Vec<String> {
        self.backends
            .iter()
            .map(|b| b.capabilities().name.clone())
            .collect()
    }

    /// Replicate: run `f` on every device's backend, collecting one buffer per device.
    fn replicate<F>(&self, f: F) -> Result<Box<dyn Buffer>>
    where
        F: Fn(&VulkanBackend) -> Result<Box<dyn Buffer>>,
    {
        let mut bufs = Vec::with_capacity(self.backends.len());
        for b in &self.backends {
            bufs.push(f(b)?);
        }
        Ok(Box::new(PipelineBuffer { device: None, bufs }))
    }

    /// Build the per-device partition of `graph` under `bindings` (called once per plan).
    fn prepare(&self, graph: &Graph, bindings: &Bindings) -> Result<Prepared> {
        let n_ops = graph.ops.len();
        let (op_dev, _) = partition_pipeline_ops(graph, |t| match bindings.get(t) {
            Some(buf) => Ok(as_pipe(buf)?.single_device()),
            None => Ok(None),
        })?;
        let mut reads: Vec<TensorId> = Vec::new();
        let mut writes: Vec<TensorId> = Vec::new();

        // ── contiguous segments ──────────────────────────────────────────────────────────────
        let mut segments: Vec<Segment> = Vec::new();
        let mut start = 0usize;
        while start < n_ops {
            let d = op_dev[start];
            let mut end = start + 1;
            while end < n_ops && op_dev[end] == d {
                end += 1;
            }
            let sub = crate::multi::segment(graph, start..end);
            let pos_dep = sub.ops.iter().any(crate::multi::op_is_position_dependent);
            let plan = self.backends[d].compile(&sub)?;

            // Every tensor this segment's ops read or write, deduplicated once here so each
            // execute binds the segment without re-walking its ops.
            let mut needed: Vec<TensorId> = Vec::new();
            let mut needed_seen: std::collections::HashSet<TensorId> =
                std::collections::HashSet::new();
            for op in &graph.ops[start..end] {
                reads.clear();
                writes.clear();
                op.visit_io(|t| reads.push(t), |t| writes.push(t));
                for &t in reads.iter().chain(&writes) {
                    if needed_seen.insert(t) {
                        needed.push(t);
                    }
                }
            }

            // ── cut tensors into this segment ────────────────────────────────────────────────
            // A REPLICATED bound tensor written by an earlier op and read by an op in THIS segment
            // must be handed off from the device that LAST wrote it (its true producer, tracked via
            // `last_writer_devices`) — NOT blindly from the previous segment's device, which is wrong
            // for any replicated op-written tensor produced, then skipped a segment, then read later.
            let cut = if !segments.is_empty() {
                // (tensor's last-writer device) over all ops before this segment.
                let last_writer = last_writer_devices(
                    graph.ops[..start]
                        .iter()
                        .zip(op_dev[..start].iter().copied()),
                );
                // tensors read in this segment
                let mut read_here: std::collections::HashSet<TensorId> =
                    std::collections::HashSet::new();
                for op in &graph.ops[start..end] {
                    op.visit_io(
                        |t| {
                            read_here.insert(t);
                        },
                        |_| {},
                    );
                }
                let mut cuts = Vec::new();
                for &t in &read_here {
                    let Some(&producer) = last_writer.get(&t) else {
                        continue; // not written before this segment (a fresh input / read-only)
                    };
                    let Some(buf) = bindings.get(t) else {
                        continue;
                    };
                    let pb = as_pipe(buf)?;
                    if !pb.is_replicated() {
                        continue; // single-device tensors don't cross (they're layer-local)
                    }
                    if producer == d {
                        continue; // already resident on this device's replica (no handoff needed)
                    }
                    let bytes = pb.len_bytes();
                    let ho = self.build_handoff(producer, d, bytes);
                    cuts.push((t, producer, ho));
                }
                cuts
            } else {
                Vec::new()
            };

            segments.push(Segment {
                device: d,
                plan,
                needed,
                cut,
                pos_dep,
            });
            start = end;
        }
        Ok(Prepared { segments })
    }

    /// Set up a residual handoff producer→consumer: direct VRAM P2P `dma-buf` first, then shared
    /// system-memory `dma-buf` fallback, else host-bounce (latching P2P off for the session on
    /// full fallback).
    fn build_handoff(&self, producer: usize, consumer: usize, bytes: usize) -> Handoff {
        let supported = self.backends[producer].p2p_supported(P2pHandleType::DmaBuf)
            && self.backends[consumer].p2p_supported(P2pHandleType::DmaBuf);
        self.p2p_latch.get_or_fallback(
            supported,
            || match p2p_export_and_import_pair(
                &self.backends[producer],
                &self.backends[consumer],
                bytes,
                P2pHandleType::DmaBuf,
            ) {
                Ok(P2pPairOutcome::DirectVram { export, imported }) => {
                    tracing::info!(
                        "pipeline: Vulkan{producer}→Vulkan{consumer} handoff using direct \
                             VRAM P2P ({bytes} bytes)"
                    );
                    Some(Handoff::P2p {
                        imported,
                        export: Box::new(export),
                    })
                }
                Ok(P2pPairOutcome::SharedSysmemDmaBuf {
                    export,
                    imported,
                    vram_error,
                }) => {
                    tracing::info!(
                        "pipeline: Vulkan{producer}→Vulkan{consumer} handoff using shared \
                             sysmem dma-buf ({bytes} bytes; direct VRAM P2P rejected: \
                             {vram_error})"
                    );
                    Some(Handoff::P2p {
                        imported,
                        export: Box::new(export),
                    })
                }
                Err(e) => {
                    tracing::warn!(
                        "pipeline: P2P handoff Vulkan{producer}→Vulkan{consumer} unavailable \
                             ({e}); using host-bounce handoff"
                    );
                    None
                }
            },
            || Handoff::Host {
                scratch: Mutex::new(vec![0u8; bytes]),
            },
        )
    }

    /// Move the residual for cut tensor `t` from `producer` to `consumer` (the replicas live in the
    /// bound [`PipelineBuffer`]). The producer's segment has already run + synced.
    fn transfer(
        &self,
        t: TensorId,
        producer: usize,
        consumer: usize,
        ho: &Handoff,
        bindings: &Bindings,
    ) -> Result<()> {
        let pb = as_pipe(
            bindings
                .get(t)
                .ok_or_else(|| be("pipeline: cut tensor not bound at transfer"))?,
        )?;
        let src = pb.on(producer)?;
        let dst = pb.on(consumer)?;
        let bytes = pb.len_bytes();
        match ho {
            Handoff::P2p { export, imported } => {
                // producer replica → shared export (producer-local), RELEASING the export to
                // QUEUE_FAMILY_EXTERNAL; then ACQUIRE the imported alias from EXTERNAL and read it →
                // consumer replica (the PCIe read). The QF ownership transfer satisfies the EXCLUSIVE
                // external buffer's cross-family requirement (the queue_wait_idle fence alone does
                // not); each helper submits + drains + frees its own command buffer.
                self.backends[producer].p2p_publish_copy(src, export.buffer(), bytes)?;
                self.backends[consumer].p2p_gather_copy(imported.as_ref(), dst, bytes)?;
            }
            Handoff::Host { scratch } => {
                let mut host = scratch.lock().expect("handoff scratch poisoned");
                self.backends[producer].download(src, &mut host)?;
                self.backends[consumer].upload(dst, &host)?;
            }
        }
        Ok(())
    }
}

impl Backend for PipelineBackend {
    fn name(&self) -> &str {
        "vulkan-pipeline"
    }

    fn eb_sample_stats(&self) -> bool {
        self.backends.iter().all(|b| b.eb_sample_stats())
    }

    fn sc_softmax_linear(&self, rows: usize, vocab: usize, ne: usize) -> bool {
        self.backends
            .iter()
            .all(|b| b.sc_softmax_linear(rows, vocab, ne))
    }

    fn capabilities(&self) -> Capabilities {
        // The devices' most conservative caps (see `crate::multi::conservative_capabilities`)
        // with GPU-resident decode replay, GPU sampling, penalties, and argmax LEFT ON: each stage
        // replays its own segment, and logits/Readback/penalties/sampling all live on the last
        // device. `embed_gather` stays OFF because `device_for_weight` places `token_embd*` on
        // `last_device()` for tied LM heads (which would violate monotonic stage order if read at
        // op 0) and `use_ids` makes `hidden` an `Internal` tensor rather than a replicated handoff
        // `Input` — enabling it requires a separate binder/handoff change.
        let mut c = crate::multi::conservative_capabilities(&self.backends);
        c.embed_gather = false;
        // The residual stream crosses devices between stages, so the caller's buffer is not what
        // the later layers wrote.
        c.graph_input_inplace = false;
        c
    }

    fn memory(&self) -> Option<&dyn infr_core::backend::DeviceMemory> {
        None
    }

    /// One rank with `moe.int8_experts` off keeps the small-batch expert path, whose chunk caps
    /// the world's (the same conservative rule as the merged `i8_dot`).
    fn moe_experts_int8(&self) -> Option<bool> {
        Some(
            self.backends
                .iter()
                .all(|b| b.moe_experts_int8().unwrap_or(true)),
        )
    }

    /// One rank that does not serve the layer from its batched fp32 K-quant expert GEMM keeps the
    /// small-batch expert path, whose chunk caps the world's (the same conservative rule as the
    /// merged `i8_dot`).
    fn moe_experts_kq_fma(&self, gemm: &infr_core::backend::MoeExpertGemm) -> Option<bool> {
        Some(
            self.backends
                .iter()
                .all(|b| b.moe_experts_kq_fma(gemm).unwrap_or(false)),
        )
    }

    fn mla_native_q8_weights(
        &self,
        n_head: u32,
        kv_lora_rank: u32,
        qk_nope_dim: u32,
        v_head_dim: u32,
    ) -> bool {
        self.backends
            .iter()
            .all(|b| b.mla_native_q8_weights(n_head, kv_lora_rank, qk_nope_dim, v_head_dim))
    }

    fn alloc(&self, bytes: usize, usage: BufferUsage) -> Result<Box<dyn Buffer>> {
        match usage {
            BufferUsage::KvCache => {
                let d = unlayered_kv_device(self.backends.len())?;
                Ok(PipelineBuffer::single(
                    d,
                    self.backends[d].alloc(bytes, usage)?,
                ))
            }
            BufferUsage::Readback => {
                let d = self.last_device();
                Ok(PipelineBuffer::single(
                    d,
                    self.backends[d].alloc(bytes, usage)?,
                ))
            }
            // Weights (ones-vectors / rope come through here — per-layer weights bypass alloc via
            // the binder), Staging (hidden/positions), Activations, HostWeights: replicate.
            _ => self.replicate(|b| b.alloc(bytes, usage)),
        }
    }

    fn alloc_kv(&self, bytes: usize, layer: usize) -> Result<Box<dyn Buffer>> {
        let d = kv_device_for_layer(&self.layer_device, layer)?;
        Ok(PipelineBuffer::single(
            d,
            self.backends[d].alloc(bytes, BufferUsage::KvCache)?,
        ))
    }

    fn alloc_uninit(&self, bytes: usize, usage: BufferUsage) -> Result<Box<dyn Buffer>> {
        match usage {
            BufferUsage::KvCache => {
                let d = unlayered_kv_device(self.backends.len())?;
                Ok(PipelineBuffer::single(
                    d,
                    self.backends[d].alloc_uninit(bytes, usage)?,
                ))
            }
            BufferUsage::Readback => {
                let d = self.last_device();
                Ok(PipelineBuffer::single(
                    d,
                    self.backends[d].alloc_uninit(bytes, usage)?,
                ))
            }
            _ => self.replicate(|b| b.alloc_uninit(bytes, usage)),
        }
    }

    fn upload(&self, dst: &dyn Buffer, src: &[u8]) -> Result<()> {
        let pb = as_pipe(dst)?;
        match pb.single_device() {
            Some(d) => self.backends[d].upload(pb.bufs[0].as_ref(), src),
            None => {
                for (d, b) in self.backends.iter().zip(&pb.bufs) {
                    d.upload(b.as_ref(), src)?;
                }
                Ok(())
            }
        }
    }

    fn download(&self, src: &dyn Buffer, dst: &mut [u8]) -> Result<()> {
        let pb = as_pipe(src)?;
        // Single-device: read its device. Replicated: read device 0 (the residual/positions are
        // identical across replicas after a step, and no caller downloads a replicated buffer on a
        // hot path).
        let d = pb.single_device().unwrap_or(0);
        self.backends[d].download(pb.on(d)?, dst)
    }

    fn copy_buffer(&self, src: &dyn Buffer, dst: &dyn Buffer, bytes: usize) -> Result<()> {
        let (s, d) = (as_pipe(src)?, as_pipe(dst)?);
        // Both must share a device (KV fork/seed copies are same-layer → same device). A common
        // single device, or a replica set: copy on every shared device.
        match check_copy_target(s.single_device(), d.single_device(), "copy_buffer")? {
            CopyTarget::Single(dev) => {
                self.backends[dev].copy_buffer(s.bufs[0].as_ref(), d.bufs[0].as_ref(), bytes)
            }
            CopyTarget::Replicated => {
                for (i, b) in self.backends.iter().enumerate() {
                    b.copy_buffer(s.on(i)?, d.on(i)?, bytes)?;
                }
                Ok(())
            }
        }
    }

    /// [`copy_buffer`](Backend::copy_buffer)'s device routing, seeding through each device's own
    /// [`VulkanBackend::copy_kv_prefix`] so the planar Q8_0 layout is handled where it lives.
    fn copy_kv_prefix(
        &self,
        src: &dyn Buffer,
        dst: &dyn Buffer,
        dtype: DType,
        elems: usize,
        cap: usize,
    ) -> Result<()> {
        let (s, d) = (as_pipe(src)?, as_pipe(dst)?);
        match check_copy_target(s.single_device(), d.single_device(), "copy_kv_prefix")? {
            CopyTarget::Single(dev) => self.backends[dev].copy_kv_prefix(
                s.bufs[0].as_ref(),
                d.bufs[0].as_ref(),
                dtype,
                elems,
                cap,
            ),
            CopyTarget::Replicated => {
                for (i, b) in self.backends.iter().enumerate() {
                    b.copy_kv_prefix(s.on(i)?, d.on(i)?, dtype, elems, cap)?;
                }
                Ok(())
            }
        }
    }

    fn compile(&self, graph: &Graph) -> Result<Box<dyn Plan>> {
        crate::adapter::check_multi_device_fields(graph)?;
        Ok(Box::new(PipelinePlan {
            graph: graph.clone(),
            prepared: Mutex::new(None),
        }))
    }

    fn execute(&self, plan: &dyn Plan, bindings: &Bindings) -> Result<()> {
        let pp = plan
            .as_any()
            .downcast_ref::<PipelinePlan>()
            .ok_or_else(|| be("pipeline: execute got a non-pipeline plan"))?;
        let mut guard = pp.prepared.lock().expect("pipeline plan poisoned");
        if guard.is_none() {
            *guard = Some(self.prepare(&pp.graph, bindings)?);
        }
        let prep = guard.as_ref().expect("prepared just set");

        for seg in &prep.segments {
            // Hand each cut tensor off from the device that LAST wrote it (already run + synced —
            // op_dev is monotonic, so every producer's segment precedes this one) into this segment.
            for (t, producer, ho) in &seg.cut {
                self.transfer(*t, *producer, seg.device, ho, bindings)?;
            }
            // Per-device bindings: resolve every bound tensor to this device's buffer/replica.
            let d = seg.device;
            let mut sub = Bindings::new();
            for t in &seg.needed {
                if let Some(buf) = bindings.get(*t) {
                    sub.bind(*t, as_pipe(buf)?.on(d)?);
                }
            }
            self.backends[d].execute(seg.plan.as_ref(), &sub)?;
            self.backends[d].sync()?;
        }
        Ok(())
    }

    fn max_decode_chain(&self) -> usize {
        // Multi-GPU hands off the residual between stages on every token, so decode steps do not
        // chain into a single cross-token submission.
        1
    }

    fn decode_replay_ready(&self, plan: &dyn Plan, bindings: &Bindings) -> bool {
        let Some(pp) = plan.as_any().downcast_ref::<PipelinePlan>() else {
            return false;
        };
        if pp.graph.no_decode_replay {
            return false;
        }
        let mut guard = pp.prepared.lock().expect("pipeline plan poisoned");
        if guard.is_none() {
            match self.prepare(&pp.graph, bindings) {
                Ok(prep) => *guard = Some(prep),
                Err(_) => return false,
            }
        }
        let prep = guard.as_ref().expect("prepared just set");
        let empty = Bindings::new();
        prep.segments.iter().any(|s| s.pos_dep)
            && prep
                .segments
                .iter()
                .filter(|s| s.pos_dep)
                .all(|s| self.backends[s.device].decode_replay_ready(s.plan.as_ref(), &empty))
    }

    fn sync(&self) -> Result<()> {
        for b in &self.backends {
            b.sync()?;
        }
        Ok(())
    }

    fn kv_overflow_report(&self) {
        infr_core::backend::kv_overflow_report_each(&self.backends);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A minimal op writing `dst` and nothing else, for the last-writer tests.
    fn copy_to(dst: TensorId) -> infr_core::graph::Op {
        infr_core::graph::Op::Copy {
            src: TensorId(0),
            src_off: 0,
            dst,
            dst_off: 0,
            n: 1,
        }
    }

    #[test]
    fn last_writer_is_the_most_recent_producer_device() {
        let t = |n: u32| TensorId(n);
        // Op sequence (writes, device):
        //   op0 writes t10 on device 0
        //   op1 writes t11 on device 0
        //   op2 writes t10 on device 1   (re-writes t10 — device 1 is now its last writer)
        //   op3 writes t12 on device 1
        let ops = [
            copy_to(t(10)),
            copy_to(t(11)),
            copy_to(t(10)),
            copy_to(t(12)),
        ];
        let m = last_writer_devices(ops.iter().zip([0usize, 0, 1, 1]));
        assert_eq!(m.get(&t(10)), Some(&1)); // last writer wins (device 1), NOT the first (0)
        assert_eq!(m.get(&t(11)), Some(&0));
        assert_eq!(m.get(&t(12)), Some(&1));
        assert_eq!(m.get(&t(99)), None); // never written
    }

    #[test]
    fn last_writer_handoff_source_is_producer_not_prev_segment() {
        // The bug this guards: a tensor written on device 0, skipped over the device-1 segment, then
        // read on device 2 must hand off from device 0 (its producer), not device 1 (prev segment).
        let t = |n: u32| TensorId(n);
        let ops = [copy_to(t(1)), copy_to(t(2))];
        let m = last_writer_devices(ops.iter().zip([0usize, 1])); // t1 producer = device 0
        assert_eq!(m.get(&t(1)), Some(&0));
    }

    /// Dummy buffer for device-free `PipelineBuffer` unit tests.
    struct DummyBuf(usize);

    impl Buffer for DummyBuf {
        fn len_bytes(&self) -> usize {
            self.0
        }
        fn as_any(&self) -> &dyn std::any::Any {
            self
        }
    }

    #[test]
    fn multi_kv_sets_place_each_layer_on_its_owning_stage() {
        let map = PipelineBackend::balanced_layer_map(6, 3);
        assert_eq!(map, vec![0, 0, 1, 1, 2, 2]);

        // Two full KV sets (e.g. cold slot + forked slot) and a sparse subset (e.g. MTP recurrent
        // checkpoint on layers 1, 3, 5) all resolve every layer to its owning stage regardless of
        // allocation order.
        for _set in 0..3 {
            for (l, &want_dev) in map.iter().enumerate() {
                assert_eq!(kv_device_for_layer(&map, l).expect("valid layer"), want_dev);
                assert_eq!(kv_device_for_layer(&map, l).expect("valid layer"), want_dev);
            }
        }
        for (l, want_dev) in [(5, 2), (1, 0), (3, 1)] {
            assert_eq!(
                kv_device_for_layer(&map, l).expect("sparse layer"),
                want_dev
            );
        }

        // An out-of-range layer index is refused rather than silently clamped to the last stage.
        let err = kv_device_for_layer(&map, 6)
            .expect_err("layer past n_layer must be refused")
            .to_string();
        assert!(err.contains("out of range"), "{err}");

        // Layer-less KvCache allocation is allowed on a single device and refused across devices.
        assert_eq!(unlayered_kv_device(1).expect("1-device unlayered"), 0);
        let err = unlayered_kv_device(2)
            .expect_err("unlayered KvCache across devices must be refused")
            .to_string();
        assert!(err.contains("Backend::alloc_kv"), "{err}");
    }

    #[test]
    fn copy_kv_prefix_matches_same_stage_and_refuses_cross_stage() {
        let map = PipelineBackend::balanced_layer_map(4, 2);
        // Two KV sets: layer l in set 0 and layer l in set 1 share the same stage.
        for l in 0..4 {
            let d0 = kv_device_for_layer(&map, l).expect("set 0 layer");
            let d1 = kv_device_for_layer(&map, l).expect("set 1 layer");
            assert_eq!(
                check_copy_target(Some(d0), Some(d1), "copy_kv_prefix")
                    .expect("same-layer copy across KV sets"),
                CopyTarget::Single(d0)
            );
        }
        // Replicated-to-replicated copy is allowed.
        assert_eq!(
            check_copy_target(None, None, "copy_kv_prefix").expect("replicated copy"),
            CopyTarget::Replicated
        );
        // Cross-stage KV copy (layer 0 on stage 0 -> layer 2 on stage 1) is refused.
        let err = check_copy_target(Some(0), Some(1), "copy_kv_prefix")
            .expect_err("cross-stage copy must be refused")
            .to_string();
        assert!(err.contains("across devices (0 -> 1)"), "{err}");
        // Single-vs-replicated copy is refused.
        let err = check_copy_target(Some(0), None, "copy_buffer")
            .expect_err("single-to-replicated copy must be refused")
            .to_string();
        assert!(err.contains("single-device and a replicated"), "{err}");
    }

    #[test]
    fn pipeline_buffer_refuses_wrong_stage_usage() {
        let stage0_kv = PipelineBuffer {
            device: Some(0),
            bufs: vec![Box::new(DummyBuf(128))],
        };
        assert_eq!(stage0_kv.on(0).expect("owning stage").len_bytes(), 128);
        let err = stage0_kv
            .on(1)
            .err()
            .expect("using a stage-0 KV buffer on stage 1 must be refused")
            .to_string();
        assert!(
            err.contains("device-0 buffer is needed on device 1"),
            "{err}"
        );

        let replicated = PipelineBuffer {
            device: None,
            bufs: vec![Box::new(DummyBuf(64)), Box::new(DummyBuf(64))],
        };
        assert_eq!(replicated.on(0).expect("replica 0").len_bytes(), 64);
        assert_eq!(replicated.on(1).expect("replica 1").len_bytes(), 64);
    }

    #[test]
    fn multi_kv_sets_partition_identically_and_refuse_misplaced_kv_stage() {
        use infr_core::graph::{AttnMask, Op};
        use infr_core::tensor::TensorDesc;

        let (ne, n_head, n_kv, hd) = (8usize, 2usize, 2usize, 4usize);
        let mut g = Graph::new();
        let hidden = g.input(TensorDesc::new(vec![1, ne], DType::F32));
        let k0 = g.input(TensorDesc::new(vec![4, n_kv * hd], DType::F16));
        let v0 = g.input(TensorDesc::new(vec![4, n_kv * hd], DType::F16));
        let w0 = g.weight(TensorDesc::new(vec![ne, ne], DType::F32));
        let k1 = g.input(TensorDesc::new(vec![4, n_kv * hd], DType::F16));
        let v1 = g.input(TensorDesc::new(vec![4, n_kv * hd], DType::F16));
        let w1 = g.weight(TensorDesc::new(vec![ne, ne], DType::F32));
        let attn0 = g.internal(TensorDesc::new(vec![1, ne], DType::F32));
        let attn1 = g.internal(TensorDesc::new(vec![1, ne], DType::F32));

        // Layer 0 (stage 0)
        g.push(Op::Attention {
            q: hidden,
            k_cache: k0,
            v_cache: v0,
            dst: attn0,
            rows: 1,
            kv_len: 1,
            n_head: n_head as u32,
            n_kv: n_kv as u32,
            head_dim: hd as u32,
            scale: 0.5,
            mask: AttnMask::Causal,
            pos: 0,
            sinks: None,
            key_bias: None,
            comp: None,
        });
        g.push(Op::Linear {
            x: attn0,
            weight: w0,
            dst: hidden,
            m: 1,
            in_f: ne as u32,
            out_f: ne as u32,
            w_off: 0,
        });
        // Layer 1 (stage 1)
        g.push(Op::Attention {
            q: hidden,
            k_cache: k1,
            v_cache: v1,
            dst: attn1,
            rows: 1,
            kv_len: 1,
            n_head: n_head as u32,
            n_kv: n_kv as u32,
            head_dim: hd as u32,
            scale: 0.5,
            mask: AttnMask::Causal,
            pos: 0,
            sinks: None,
            key_bias: None,
            comp: None,
        });
        g.push(Op::Linear {
            x: attn1,
            weight: w1,
            dst: hidden,
            m: 1,
            in_f: ne as u32,
            out_f: ne as u32,
            w_off: 0,
        });

        let map = PipelineBackend::balanced_layer_map(2, 2);
        // Set 0 and Set 1 both place k0/v0 on layer 0's stage and k1/v1 on layer 1's stage.
        for _set in 0..2 {
            let (op_dev, ends) = partition_pipeline_ops(&g, |tid| {
                if tid == w0 || tid == k0 || tid == v0 {
                    Ok(Some(kv_device_for_layer(&map, 0)?))
                } else if tid == w1 || tid == k1 || tid == v1 {
                    Ok(Some(kv_device_for_layer(&map, 1)?))
                } else {
                    Ok(None)
                }
            })
            .expect("multi-KV-set bindings partition cleanly");
            assert_eq!(op_dev, vec![0, 0, 1, 1]);
            assert_eq!(ends, vec![2, 4]);
        }

        // Binding layer 1's KV buffer (stage 1) to layer 0's v_cache while k0 is on stage 0 is
        // refused as a cross-device operand.
        let err = partition_pipeline_ops(&g, |tid| {
            if tid == w0 || tid == k0 {
                Ok(Some(0))
            } else if tid == v0 || tid == w1 || tid == k1 || tid == v1 {
                Ok(Some(1))
            } else {
                Ok(None)
            }
        })
        .expect_err("wrong-stage KV buffer must be refused")
        .to_string();
        assert!(err.contains("reads operands on two devices"), "{err}");
    }

    /// `alloc_kv(bytes, layer)` places multiple full KV sets and partial/MTP subsets on each
    /// layer's owning stage; `copy_kv_prefix` succeeds between matching layers across sets and is
    /// refused across stages; out-of-range layers and layer-less multi-device KV allocs are
    /// refused.
    #[test]
    #[ignore = "requires a Vulkan GPU (two for the multi-device leg)"]
    fn multi_kv_sets_place_each_layer_on_its_stage_and_refuse_cross_stage_copy() {
        let Some(devs) = crate::test_gpus() else {
            return;
        };
        let n_layer = 2;
        let check = |pb: &PipelineBackend| {
            // Allocate two full KV sets (slot 0 + forked slot 1) plus a sparse checkpoint on layer
            // 1 only, verifying every buffer lands on its layer's owning stage.
            let mut sets = Vec::new();
            for _ in 0..2 {
                let mut ks = Vec::new();
                let mut vs = Vec::new();
                for l in 0..n_layer {
                    let k = pb.alloc_kv(256, l).expect("K alloc_kv");
                    let v = pb.alloc_kv(256, l).expect("V alloc_kv");
                    assert_eq!(
                        as_pipe(k.as_ref()).unwrap().single_device(),
                        Some(pb.layer_device(l))
                    );
                    assert_eq!(
                        as_pipe(v.as_ref()).unwrap().single_device(),
                        Some(pb.layer_device(l))
                    );
                    ks.push(k);
                    vs.push(v);
                }
                sets.push((ks, vs));
            }
            let ckpt = pb.alloc_kv(256, 1).expect("sparse checkpoint alloc_kv");
            assert_eq!(
                as_pipe(ckpt.as_ref()).unwrap().single_device(),
                Some(pb.layer_device(1))
            );

            // Seed slot 1 from slot 0 via copy_kv_prefix on every layer.
            let payload: Vec<u8> = (0u8..128).collect();
            for l in 0..n_layer {
                pb.upload(sets[0].0[l].as_ref(), &payload).expect("upload");
                pb.copy_kv_prefix(
                    sets[0].0[l].as_ref(),
                    sets[1].0[l].as_ref(),
                    DType::F16,
                    64,
                    128,
                )
                .expect("same-stage copy_kv_prefix succeeds");
                let mut got = vec![0u8; 128];
                pb.download(sets[1].0[l].as_ref(), &mut got)
                    .expect("download");
                assert_eq!(got, payload);
            }

            // Out-of-range layer index is always refused.
            let err = pb
                .alloc_kv(256, n_layer)
                .err()
                .expect("out-of-range layer must be refused")
                .to_string();
            assert!(err.contains("out of range"), "{err}");

            sets
        };

        let one = PipelineBackend::new(
            vec![VulkanBackend::new().expect("vulkan")],
            PipelineBackend::balanced_layer_map(n_layer, 1),
            false,
        )
        .expect("1-device pipeline");
        check(&one);
        one.alloc(256, BufferUsage::KvCache)
            .expect("1-device pipeline accepts unlayered KvCache alloc");
        one.alloc_uninit(256, BufferUsage::KvCache)
            .expect("1-device pipeline accepts unlayered KvCache alloc_uninit");

        if devs.len() < 2 {
            infr_testkit::note_skip(&"the multi-device leg needs >=2 Vulkan devices");
            return;
        }
        let two = PipelineBackend::new(
            devs.iter()
                .take(2)
                .map(|d| VulkanBackend::new_on(d.index).expect("open device"))
                .collect(),
            PipelineBackend::balanced_layer_map(n_layer, 2),
            false,
        )
        .expect("2-device pipeline");
        let sets = check(&two);

        // Cross-stage copy_kv_prefix (layer 0 on device 0 -> layer 1 on device 1) is refused.
        let err = two
            .copy_kv_prefix(
                sets[0].0[0].as_ref(),
                sets[1].0[1].as_ref(),
                DType::F16,
                64,
                128,
            )
            .expect_err("cross-stage copy_kv_prefix must be refused")
            .to_string();
        assert!(err.contains("across devices (0 -> 1)"), "{err}");

        // Layer-less KvCache alloc is refused across devices.
        let err = two
            .alloc_uninit(256, BufferUsage::KvCache)
            .err()
            .expect("unlayered KvCache alloc_uninit must be refused across devices")
            .to_string();
        assert!(err.contains("Backend::alloc_kv"), "{err}");
    }

    #[test]
    fn pipeline_layout_rejects_empty_backends_empty_layer_device_oob_and_decreasing() {
        assert!(PipelineBackend::new(vec![], vec![0], false).is_err());
        assert!(validate_pipeline_layout(0, &[0]).is_err());
        let err = validate_pipeline_layout(2, &[])
            .expect_err("empty layer_device must fail rather than panic OOB later");
        assert!(err.to_string().contains("layer_device"), "{err}");
        assert!(validate_pipeline_layout(2, &[0, 2]).is_err());
        assert!(validate_pipeline_layout(2, &[1, 0]).is_err());
        assert!(validate_pipeline_layout(2, &[0, 0, 1, 1]).is_ok());
    }

    #[test]
    fn pipeline_partition_places_embed_gather_on_stage_0_and_sample_argmax_on_last_stage() {
        use infr_core::graph::Op;
        use infr_core::tensor::TensorDesc;

        let ne = 8usize;
        let vocab = 16usize;
        let mut g = Graph::new();
        let tok_ids = g.input(TensorDesc::new(vec![1], DType::I32));
        let w_embd = g.weight(TensorDesc::new(vec![vocab, ne], DType::Q8_0));
        // Bound Input so `hidden` is handed off across stages (not Internal).
        let hidden = g.input(TensorDesc::new(vec![1, ne], DType::F32));
        let w_s0 = g.weight(TensorDesc::new(vec![ne, ne], DType::F32));
        let w_s1 = g.weight(TensorDesc::new(vec![ne, ne], DType::F32));
        let w_lm = g.weight(TensorDesc::new(vec![vocab, ne], DType::F32));
        let logits = g.output(TensorDesc::new(vec![1, vocab], DType::F32));
        let u_in = g.input(TensorDesc::new(vec![1], DType::F32));
        let argmax_id = g.output(TensorDesc::new(vec![1], DType::F32));
        let sample_id = g.output(TensorDesc::new(vec![1], DType::F32));

        // Op 0: EmbedGather (stage 0)
        g.push(Op::EmbedGather {
            ids: tok_ids,
            table: w_embd,
            dst: hidden,
            rows: 1,
            ne: ne as u32,
            scale: 1.0,
        });
        // Op 1: stage-0 layer projection
        g.push(Op::Linear {
            x: hidden,
            weight: w_s0,
            dst: hidden,
            m: 1,
            in_f: ne as u32,
            out_f: ne as u32,
            w_off: 0,
        });
        // Op 2: stage-1 (last stage) layer projection
        g.push(Op::Linear {
            x: hidden,
            weight: w_s1,
            dst: hidden,
            m: 1,
            in_f: ne as u32,
            out_f: ne as u32,
            w_off: 0,
        });
        // Op 3: LM head on last stage
        g.push(Op::Linear {
            x: hidden,
            weight: w_lm,
            dst: logits,
            m: 1,
            in_f: ne as u32,
            out_f: vocab as u32,
            w_off: 0,
        });
        // Op 4 & 5: Argmax and Sample on last stage
        g.push(Op::Argmax {
            x: logits,
            dst: argmax_id,
            n: vocab as u32,
            rows: 1,
        });
        g.push(Op::Sample {
            x: logits,
            u: u_in,
            dst: sample_id,
            n: vocab as u32,
            top_k: 4,
            temp: 0.8,
            top_p: 0.9,
            min_p: 0.05,
        });

        let (op_dev, ends) = partition_pipeline_ops(&g, |tid| {
            Ok(if tid == w_embd || tid == w_s0 {
                Some(0)
            } else if tid == w_s1
                || tid == w_lm
                || tid == logits
                || tid == argmax_id
                || tid == sample_id
            {
                Some(1)
            } else {
                None
            })
        })
        .expect("stage 0 EmbedGather + last-stage Argmax/Sample partitions cleanly");

        assert_eq!(op_dev, vec![0, 0, 1, 1, 1, 1]);
        assert_eq!(ends, vec![2, 6]);
    }

    /// Pipeline partitioning forwards `Op::Attention { sinks: Some(_) }` and `Op::MoeFfn` with
    /// `Activation::SwigluOai` and all router/expert biases intact on the owning stage, and
    /// refuses a sink or bias placed on a different device than the layer it belongs to.
    #[test]
    fn pipeline_partition_forwards_attention_sinks_and_moe_biases_on_owning_stage() {
        use infr_core::graph::{Activation, AttnMask, MoeGating, Op};
        use infr_core::tensor::TensorDesc;

        let (ne, n_head, n_kv, hd, n_expert, nff) =
            (16usize, 4usize, 2usize, 4usize, 4usize, 16usize);
        let mut g = Graph::new();
        let hidden = g.input(TensorDesc::new(vec![1, ne], DType::F32));
        let k_cache = g.input(TensorDesc::new(vec![4, n_kv * hd], DType::F16));
        let v_cache = g.input(TensorDesc::new(vec![4, n_kv * hd], DType::F16));
        let sinks = g.weight(TensorDesc::new(vec![n_head], DType::F32));
        let attn_out = g.internal(TensorDesc::new(vec![1, ne], DType::F32));
        let router = g.weight(TensorDesc::new(vec![n_expert, ne], DType::Q8_0));
        let router_b = g.weight(TensorDesc::new(vec![n_expert], DType::F32));
        let gate = g.weight(TensorDesc::new(vec![n_expert, nff, ne], DType::Q8_0));
        let up = g.weight(TensorDesc::new(vec![n_expert, nff, ne], DType::Q8_0));
        let down = g.weight(TensorDesc::new(vec![n_expert, ne, nff], DType::Q8_0));
        let gate_b = g.weight(TensorDesc::new(vec![n_expert, nff], DType::F32));
        let up_b = g.weight(TensorDesc::new(vec![n_expert, nff], DType::F32));
        let down_b = g.weight(TensorDesc::new(vec![n_expert, ne], DType::F32));
        let out = g.output(TensorDesc::new(vec![1, ne], DType::F32));

        // Stage 0: Attention with sinks -> writes replicated `hidden`
        g.push(Op::Attention {
            q: hidden,
            k_cache,
            v_cache,
            dst: attn_out,
            rows: 1,
            kv_len: 1,
            n_head: n_head as u32,
            n_kv: n_kv as u32,
            head_dim: hd as u32,
            scale: 0.5,
            mask: AttnMask::Causal,
            pos: 0,
            sinks: Some(sinks),
            key_bias: None,
            comp: None,
        });
        g.push(Op::Add {
            a: hidden,
            b: attn_out,
            dst: hidden,
            n: ne as u32,
        });
        // Stage 1: SwigluOai MoeFfn with router + per-expert biases
        g.push(Op::MoeFfn {
            x: hidden,
            router_x: hidden,
            router,
            gate_exps: gate,
            up_exps: up,
            down_exps: down,
            in_scale: None,
            down_scale: None,
            fused_gate_up: false,
            dst: out,
            ne: ne as u32,
            n_expert: n_expert as u32,
            n_used: 2,
            n_ff_exp: nff as u32,
            scale: 1.0,
            act: Activation::SwigluOai,
            gating: MoeGating::Softmax,
            norm_w: true,
            weight_before: false,
            ep_band: None,
            exp_probs_b: None,
            router_b: Some(router_b),
            gate_exps_b: Some(gate_b),
            up_exps_b: Some(up_b),
            down_exps_b: Some(down_b),
            n_expert_groups: 0,
            n_expert_groups_used: 0,
            swiglu_clamp: None,
            expert_ids: None,
            ungated: false,
            router_ne: 0,
        });

        crate::adapter::check_multi_device_fields(&g)
            .expect("pipeline multi-device check accepts sinks and gpt-oss MoE biases");

        let stage_of = |tid: TensorId| -> Option<usize> {
            if tid == k_cache || tid == v_cache || tid == sinks {
                Some(0)
            } else if tid == router
                || tid == router_b
                || tid == gate
                || tid == up
                || tid == down
                || tid == gate_b
                || tid == up_b
                || tid == down_b
                || tid == out
            {
                Some(1)
            } else {
                None
            }
        };
        let (op_dev, ends) = partition_pipeline_ops(&g, |tid| Ok(stage_of(tid)))
            .expect("sinks on stage 0 and biased MoeFfn on stage 1 partition cleanly");
        assert_eq!(op_dev, vec![0, 0, 1]);
        assert_eq!(ends, vec![2, 3]);

        // Stage 0 segment preserves `sinks` untouched; stage 1 preserves all four biases untouched.
        let seg0 = crate::multi::segment(&g, 0..2);
        assert!(matches!(seg0.ops[0], Op::Attention { sinks: Some(sk), .. } if sk == sinks));
        let seg1 = crate::multi::segment(&g, 2..3);
        assert!(matches!(
            seg1.ops[0],
            Op::MoeFfn {
                act: Activation::SwigluOai,
                router_b: Some(rb),
                gate_exps_b: Some(gb),
                up_exps_b: Some(ub),
                down_exps_b: Some(db),
                ..
            } if rb == router_b && gb == gate_b && ub == up_b && db == down_b
        ));

        // Misplacing `down_exps_b` onto stage 0 while the rest of MoeFfn is on stage 1 is refused.
        let err = partition_pipeline_ops(&g, |tid| {
            Ok(if tid == down_b {
                Some(0)
            } else {
                stage_of(tid)
            })
        })
        .expect_err("misplaced down_exps_b must be refused as a cross-device operand");
        assert!(
            err.to_string().contains("reads operands on two devices"),
            "{err}"
        );

        // Misplacing `sinks` onto stage 1 while the rest of Attention is on stage 0 is refused.
        let err = partition_pipeline_ops(&g, |tid| {
            Ok(if tid == sinks { Some(1) } else { stage_of(tid) })
        })
        .expect_err("misplaced sinks must be refused as a cross-device operand");
        assert!(
            err.to_string().contains("reads operands on two devices"),
            "{err}"
        );
    }

    #[test]
    fn pipeline_p2p_latch_skips_reprobing_after_rejection_and_respects_flags() {
        #[derive(Debug, PartialEq, Eq)]
        enum Kind {
            P2p,
            Host,
        }

        // Disabled from the start (`use_p2p = false`): never probes.
        let disabled = P2pLatch::new(false);
        let mut probes = 0usize;
        for _ in 0..3 {
            let kind = disabled.get_or_fallback(
                true,
                || {
                    probes += 1;
                    Some(Kind::P2p)
                },
                || Kind::Host,
            );
            assert_eq!(kind, Kind::Host);
        }
        assert_eq!(probes, 0, "use_p2p=false must never probe P2P");

        // Unsupported pair (`supported = false`) skips probing without disabling the latch for a
        // subsequent supported pair, and healthy P2P keeps probing across plans/shapes.
        let healthy = P2pLatch::new(true);
        let mut probes = 0usize;
        assert_eq!(
            healthy.get_or_fallback(
                false,
                || {
                    probes += 1;
                    Some(Kind::P2p)
                },
                || Kind::Host,
            ),
            Kind::Host
        );
        assert_eq!(probes, 0);
        for _ in 0..3 {
            assert_eq!(
                healthy.get_or_fallback(
                    true,
                    || {
                        probes += 1;
                        Some(Kind::P2p)
                    },
                    || Kind::Host,
                ),
                Kind::P2p
            );
        }
        assert_eq!(probes, 3, "healthy P2P continues probing per boundary/plan");

        // Rejection on the first plan latches off for the rest of the session: later plans/shapes
        // skip probing and go straight to host-bounce (`1x` probe/warning instead of `3x`/`4x`).
        let rejected = P2pLatch::new(true);
        let mut probes = 0usize;
        for _ in 0..4 {
            let kind = rejected.get_or_fallback(
                true,
                || {
                    probes += 1;
                    None
                },
                || Kind::Host,
            );
            assert_eq!(kind, Kind::Host);
        }
        assert_eq!(
            probes, 1,
            "rejected P2P must probe once per session and latch off for later plans/shapes"
        );
    }
}
