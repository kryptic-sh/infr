//! The tensor-parallel ALL-REDUCE — sum each rank's partial `[tokens, n_embd]` output of a
//! row-parallel projection (attn-O / ffn-down) across all ranks so every rank ends with the full
//! sum, the residual stream identical everywhere. This is the comms-critical piece of TP: two of
//! these run per transformer layer.
//!
//! # Data path — host-LESS P2P dma-buf
//!
//! Each rank `p` publishes its partial into an EXPORTED device-local buffer `E_p`
//! ([`VulkanBackend::p2p_export`]); every other rank imports `E_p` ([`VulkanBackend::p2p_import`]) so it can read
//! `p`'s VRAM directly over PCIe (no host bounce — the campaign measured 12.9-27.2 GB/s vs 3.82
//! host-bounce). A rank then copies each peer's published partial into a local scratch and sums
//! `own + Σ peers` with an on-device `Op::Add` chain. The reduction is a FIXED rank-order sum, so it
//! is deterministic run-to-run (bit-reproducible), and — crucially for correctness — every rank
//! computes the SAME set of addends in the SAME order, so all ranks agree bit-for-bit after the
//! reduce (the residual stream can't drift between devices). A device pair that can't share a
//! dma-buf falls back to a host bounce for that transport, reported as [`AllReduceMode::Host`].
//!
//! # Sync — bounded host publish-fence wait
//!
//! The gather must not read `E_p` before rank `p` finished writing it and releasing ownership to
//! `QUEUE_FAMILY_EXTERNAL`. Rather than leaving cross-device GPU semaphore waits pending (which
//! would hang healthy ranks' queues and teardown if one rank dies or stalls), [`AllReduce`] submits
//! all ranks' publish copies with per-rank host fences, waits for every publish fence on the host
//! in short time slices up to the configured bound, and submits the gathers ONLY once every
//! publish has completed cleanly. No cross-device wait is ever pending; a lost or timed-out rank
//! poisons the world with an error naming that rank, and healthy ranks never block on a dead peer.
//!
//! # Generality
//!
//! The `publish → gather-all-peers → sum` schedule is correct for any world size `W` (each rank
//! reads `W-1` peers into `W-1` scratches, an all-to-all-ish exchange of `O(W²)` total bandwidth).
//! A ring/tree schedule (`O(W)` bandwidth) is the >2-device throughput optimization, deferred.

use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex, OnceLock, RwLock};
use std::time::{Duration, Instant};

use ash::vk;
use infr_core::backend::{Backend, Buffer, BufferUsage};
use infr_core::config::AllReduceDType;
use infr_core::error::{Error, Result};
use infr_core::tensor::DType;

use crate::tp_sem::TpFence;
use crate::{P2pExport, P2pHandleType, P2pPlacement, VulkanBackend, be};

/// Slice duration for polling per-rank fences on the host so a failed or lost rank surfaces
/// promptly instead of blocking behind another rank's full timeout bound.
const WAIT_SLICE: Duration = Duration::from_millis(1);

/// How the all-reduce moves + orders data across the device pair (for the report).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum AllReduceMode {
    /// Retained for API compatibility; [`AllReduce::new`] now selects [`Self::P2pHostFence`]
    /// (batched host publish-fence wait before submitting gathers) so no cross-device wait is
    /// ever pending on a lost rank.
    P2pSemaphore,
    /// Host-less P2P dma-buf data path, cross-device ordering by bounded sliced host waits on
    /// per-rank publish fences before submitting gathers.
    P2pHostFence,
    /// No usable cross-device dma-buf: partials bounce through host RAM. Slowest; correctness only.
    Host,
}

/// Element size (bytes) of a boundary/activation dtype — the single shared helper for the
/// tensor-parallel and expert-parallel boundary sizing (hoisted out of `tp.rs`/`ep.rs`, which had
/// byte-identical copies). Boundary tensors are plain f32 activations, so this is just the element
/// size (`block_layout` reports `(1, bytes)` for the scalar float dtypes).
pub(crate) fn dtype_bytes(dt: DType) -> usize {
    let (elems, bytes) = infr_gguf::block_layout(dt);
    bytes / elems.max(1)
}

/// Element count of a `bytes`-byte boundary in `dtype`, rejecting any boundary the reduce Add chain
/// can't sum. The reduce runs the f32 elementwise `add` shader (see
/// [`VulkanBackend::tp_gather_and_reduce`]), so an f16 (or any non-f32) boundary would have that
/// f32 Add read raw halves as garbage — reject it CLEANLY at construction instead of mis-summing
/// (or hard-erroring later in [`AllReduce::reduce`] via the `elems != bytes/4` mismatch). Carrying
/// a true f16 Add chain is deferred until the reduce gains an f16 `add`; today f32 is the only
/// correct boundary.
pub(crate) fn allreduce_elems(bytes: usize, dtype: DType) -> Result<usize> {
    if dtype != DType::F32 {
        return Err(be(format!(
            "tp all-reduce: boundary dtype {dtype:?} is unsupported — the reduce Add chain is \
             f32-only, so only an f32 boundary can be all-reduced (an f16 boundary would sum raw \
             halves as garbage)"
        )));
    }
    let esize = dtype_bytes(dtype); // 4 for f32
    if bytes == 0 || !bytes.is_multiple_of(esize) {
        return Err(be(format!(
            "tp all-reduce: boundary size {bytes} is not a positive multiple of {esize} ({dtype:?})"
        )));
    }
    Ok(bytes / esize)
}

/// Wire payload byte count for `elems` elements transported in `wire_dtype`: `elems * 4` for
/// `F32`, `elems * 2` for `F16` and `Bf16`.
pub(crate) fn wire_bytes(elems: usize, wire_dtype: AllReduceDType) -> Result<usize> {
    elems
        .checked_mul(wire_dtype.bytes_per_elem())
        .ok_or_else(|| be("tp all-reduce: wire byte size overflow"))
}

/// Backing GPU buffer byte size for `elems` elements in `wire_dtype`. Half-precision shaders pack
/// two 16-bit elements per 32-bit word (`uint[]`), so an odd element count needs 2 extra padding
/// bytes at the tail while still transferring only [`wire_bytes`] (`elems * 2`) over the bus.
pub(crate) fn wire_alloc_bytes(elems: usize, wire_dtype: AllReduceDType) -> Result<usize> {
    let wb = wire_bytes(elems, wire_dtype)?;
    match wire_dtype {
        AllReduceDType::F32 => Ok(wb),
        AllReduceDType::F16 | AllReduceDType::Bf16 => wb
            .checked_next_multiple_of(4)
            .ok_or_else(|| be("tp all-reduce: wire allocation size overflow")),
    }
}

/// Require every boundary tensor to be the SAME byte size and return it. The transport allocates
/// fixed-size export/import/scratch buffers for `elems`, and [`AllReduce::reduce`] requires
/// `elems == self.elems` exactly, so sizing to the `max` of differing boundaries would silently
/// break a model whose row-parallel boundaries differ in width. Holds trivially today (every
/// boundary is `[tokens, n_embd]`); this makes the assumption explicit and fails loudly if a
/// future model violates it.
pub(crate) fn uniform_boundary_bytes(sizes: &[usize]) -> Result<usize> {
    let mut it = sizes.iter().copied();
    let first = it.next().unwrap_or(0);
    for s in it {
        if s != first {
            return Err(be(format!(
                "tp all-reduce: boundary tensors differ in size ({first} vs {s} bytes) — the \
                 single reduce transport requires all boundaries be the same width (per-size \
                 transports are not implemented)"
            )));
        }
    }
    Ok(first)
}

/// Require every boundary tensor to share the SAME dtype and return it (deterministic, unlike a
/// last-write-wins overwrite across a `HashSet`). Rejects mixed-dtype boundaries cleanly rather
/// than silently handing one dtype to an all-reduce configured for another.
pub(crate) fn uniform_boundary_dtype(dtypes: &[DType]) -> Result<DType> {
    let mut it = dtypes.iter().copied();
    let Some(first) = it.next() else {
        return Ok(DType::F32);
    };
    for dt in it {
        if dt != first {
            return Err(be(format!(
                "tp all-reduce: boundary tensors differ in dtype ({first:?} vs {dt:?}) — the \
                 single reduce transport requires all boundaries to share one dtype"
            )));
        }
    }
    Ok(first)
}

/// Maximum number of distinct `(bytes, dtype)` all-reduce transports kept cached per multi-GPU
/// backend. Decode always hits a single `(batch=1)` entry while prefill adds at most one or two
/// chunk sizes; bounding the cache prevents unbounded VRAM growth over long server sessions with
/// varied prompt lengths.
const ALLREDUCE_CACHE_CAPACITY: usize = 4;

/// Bounded MRU cache of [`AllReduce`] transports keyed by `(bytes, dtype)`, with a latched P2P
/// availability bit.
///
/// Multi-GPU TP/EP backends disable `decode_replay`, so the decode loop compiles a fresh plan
/// per token. Caching the [`AllReduce`] transport on the backend itself ensures P2P export/import,
/// fence creation, and scratch allocation happen once per boundary shape instead of once per token
/// — and once a driver rejects P2P (falling back to [`AllReduceMode::Host`]), `p2p_enabled`
/// latches `false` so later size transitions (e.g. prefill → decode) never re-probe the rejected
/// path.
pub(crate) struct AllReduceCache {
    wire_dtype: AllReduceDType,
    inner: TransportCache<AllReduce>,
}

impl AllReduceCache {
    pub(crate) fn new(use_p2p: bool, wire_dtype: AllReduceDType) -> Self {
        Self {
            wire_dtype,
            inner: TransportCache::new(use_p2p, ALLREDUCE_CACHE_CAPACITY),
        }
    }

    #[cfg(test)]
    pub(crate) fn wire_dtype(&self) -> AllReduceDType {
        self.wire_dtype
    }

    pub(crate) fn get_or_init(
        &self,
        ranks: &[VulkanBackend],
        bytes: usize,
        dtype: DType,
    ) -> Result<Arc<AllReduce>> {
        let wire_dtype = self.wire_dtype;
        self.inner.get_or_init(bytes, dtype, wire_dtype, |try_p2p| {
            let ar = AllReduce::new(ranks, bytes, dtype, try_p2p, wire_dtype)?;
            let mode = ar.mode();
            Ok((ar, mode))
        })
    }
}

type CacheKey = (usize, DType, AllReduceDType);
type CacheEntry<T> = (CacheKey, Arc<T>);

/// Generic core of [`AllReduceCache`] so multi-step decode reuse, P2P-rejection latching across
/// prefill/decode size changes, and bounded MRU eviction are unit-tested on CPU without GPUs.
struct TransportCache<T> {
    p2p_enabled: AtomicBool,
    capacity: usize,
    entries: Mutex<Vec<CacheEntry<T>>>,
}

impl<T> TransportCache<T> {
    fn new(use_p2p: bool, capacity: usize) -> Self {
        Self {
            p2p_enabled: AtomicBool::new(use_p2p),
            capacity: capacity.max(1),
            entries: Mutex::new(Vec::new()),
        }
    }

    fn get_or_init<F>(
        &self,
        bytes: usize,
        dtype: DType,
        wire_dtype: AllReduceDType,
        build: F,
    ) -> Result<Arc<T>>
    where
        F: FnOnce(bool) -> Result<(T, AllReduceMode)>,
    {
        let key = (bytes, dtype, wire_dtype);
        let mut entries = self.entries.lock().expect("allreduce cache poisoned");
        if let Some(idx) = entries.iter().position(|(k, _)| *k == key) {
            entries[..=idx].rotate_right(1);
            return Ok(Arc::clone(&entries[0].1));
        }
        let try_p2p = self.p2p_enabled.load(Ordering::Relaxed);
        let (transport, mode) = build(try_p2p)?;
        if try_p2p && mode == AllReduceMode::Host {
            self.p2p_enabled.store(false, Ordering::Relaxed);
        }
        let arc = Arc::new(transport);
        entries.insert(0, (key, Arc::clone(&arc)));
        if entries.len() > self.capacity {
            entries.pop();
        }
        Ok(arc)
    }
}

/// Per-rank exported publish buffers paired with the cross-rank imported alias matrix
/// (`imported[r][p]` imports rank `p`'s export onto rank `r`).
type P2pRing = (Vec<Option<P2pExport>>, Vec<Vec<Option<Box<dyn Buffer>>>>);

/// Export one `dma-buf` publish buffer per rank with `placement` and cross-import every peer's
/// export on every other rank. On any failure, drops all imported aliases before the exports and
/// returns the failing error.
fn try_p2p_ring(
    ranks: &[VulkanBackend],
    alloc_bytes: usize,
    placement: P2pPlacement,
) -> Result<P2pRing> {
    let w = ranks.len();
    let mut exports: Vec<Option<P2pExport>> = (0..w).map(|_| None).collect();
    let mut imported: Vec<Vec<Option<Box<dyn Buffer>>>> =
        (0..w).map(|_| (0..w).map(|_| None).collect()).collect();

    for (p, ex) in exports.iter_mut().enumerate() {
        match ranks[p].p2p_export_with_placement(alloc_bytes, P2pHandleType::DmaBuf, placement) {
            Ok(e) => *ex = Some(e),
            Err(e) => {
                return Err(be(format!(
                    "p2p_export({placement:?}) on rank {p} failed: {e}"
                )));
            }
        }
    }
    for r in 0..w {
        for p in 0..w {
            if p == r {
                continue;
            }
            let export = exports[p].as_ref().expect("the exports were made above");
            match ranks[r].p2p_import(export) {
                Ok(buf) => imported[r][p] = Some(buf),
                Err(e) => {
                    // Drop imported aliases before exports so exported memory/fds outlive imports.
                    drop(imported);
                    drop(exports);
                    return Err(be(format!(
                        "p2p_import({placement:?}) rank{p}->rank{r} rejected: {e}"
                    )));
                }
            }
        }
    }
    Ok((exports, imported))
}

/// The per-rank all-reduce transport for ONE boundary size, set up once and reused every layer.
pub struct AllReduce {
    mode: AllReduceMode,
    p2p_placement: Option<P2pPlacement>,
    wire_dtype: AllReduceDType,
    /// Wire byte length transferred per peer (`elems * 4` for `F32`, `elems * 2` for `F16`/`Bf16`).
    wire_bytes: usize,
    /// f32 element count of the boundary tensor (`bytes / 4`).
    elems: usize,
    /// `imported[r][p]` — rank `r`'s import alias of rank `p`'s export (`p != r`; `None` at `p==r`).
    /// Only populated in a P2P mode. Declared BEFORE `exports` so imported buffers drop before the
    /// underlying exported memory and fds.
    imported: Vec<Vec<Option<Box<dyn Buffer>>>>,
    /// Rank `p`'s exported publish buffer (`Some` in a P2P mode). Indexed by producer rank.
    exports: Vec<Option<P2pExport>>,
    /// `scratch[r][p]` — rank `r`'s local buffer holding peer `p`'s partial before the sum
    /// (`None` at `p==r`). Sized to `wire_alloc_bytes(elems, wire_dtype)`.
    scratch: Vec<Vec<Option<Box<dyn Buffer>>>>,
    /// Per-rank half-precision staging buffer for Host-bounce mode when `wire_dtype != F32`
    /// (`None` in P2P mode or when `wire_dtype == F32`). Each producer casts f32 -> half here
    /// before downloading `wire_bytes` over PCIe.
    host_staging: Vec<Option<Box<dyn Buffer>>>,
    /// Per-rank reusable publish fences (P2P F32 mode). Indexed by rank.
    pub_fences: Vec<TpFence>,
    /// Host-bounce scratch, ONE buffer per producer rank (Host mode only), sized to `wire_bytes`.
    /// Each producer is downloaded ONCE into `host_bufs[p]` in parallel across ranks, then
    /// uploaded concurrently to every peer's scratch, instead of re-downloading the same producer
    /// `W-1` times.
    host_bufs: Vec<RwLock<Vec<u8>>>,
    /// Serializes concurrent `reduce` calls when multiple `TpPlan` / `EpPlan` instances share this
    /// transport via `AllReduceCache`, protecting the reusable per-rank fences, export/import
    /// buffers, and scratch buffers from concurrent Vulkan access.
    reduce_lock: Mutex<()>,
    /// First fatal failure that poisoned this all-reduce world. Set once; every later call fails
    /// fast with this error without touching any rank.
    poison: OnceLock<String>,
}

impl AllReduce {
    /// The transport mode chosen for the report.
    pub fn mode(&self) -> AllReduceMode {
        self.mode
    }

    /// The P2P memory placement (`DeviceLocal` VRAM vs `HostSysmem` shared system memory) when
    /// running in a P2P mode, or `None` in [`AllReduceMode::Host`].
    pub fn p2p_placement(&self) -> Option<P2pPlacement> {
        self.p2p_placement
    }

    /// The wire dtype used for cross-device transport (`F32`, `F16`, or `Bf16`).
    pub fn wire_dtype(&self) -> AllReduceDType {
        self.wire_dtype
    }

    /// Wire byte length transferred per peer per all-reduce (`elems * 4` for `F32`, `elems * 2`
    /// for `F16`/`Bf16`).
    pub fn wire_bytes(&self) -> usize {
        self.wire_bytes
    }

    /// Has a failed or timed-out rank poisoned this all-reduce world?
    pub fn poisoned(&self) -> bool {
        self.poison.get().is_some()
    }

    fn live(&self) -> Result<()> {
        match self.poison.get() {
            Some(msg) => Err(be(msg)),
            None => Ok(()),
        }
    }

    fn poison_with(&self, msg: String) -> Error {
        let first = self.poison.get_or_init(|| msg);
        be(first)
    }

    /// Build the all-reduce transport over `ranks` for a boundary of `bytes` bytes in `dtype`,
    /// transferring elements on the wire in `wire_dtype` (`F32`, `F16`, or `Bf16`) while always
    /// accumulating in `F32` in ascending peer order. Sets up the P2P export/import ring (when
    /// every rank supports dma-buf and `use_p2p`) + per-rank scratches. `dtype` MUST be f32 (the
    /// boundary activation is f32); any other boundary is rejected up front by `allreduce_elems`.
    pub fn new(
        ranks: &[VulkanBackend],
        bytes: usize,
        dtype: DType,
        use_p2p: bool,
        wire_dtype: AllReduceDType,
    ) -> Result<Self> {
        let w = ranks.len();
        let elems = allreduce_elems(bytes, dtype)?;
        let wb = wire_bytes(elems, wire_dtype)?;
        let alloc_bytes = wire_alloc_bytes(elems, wire_dtype)?;

        // ── choose the data + sync mode ────────────────────────────────────────────────────────
        let all_dma = use_p2p && ranks.iter().all(|b| b.p2p_supported(P2pHandleType::DmaBuf));

        let mut exports: Vec<Option<P2pExport>> = (0..w).map(|_| None).collect();
        let mut imported: Vec<Vec<Option<Box<dyn Buffer>>>> =
            (0..w).map(|_| (0..w).map(|_| None).collect()).collect();
        let mut p2p_placement: Option<P2pPlacement> = None;

        if all_dma {
            // Tier 1: direct VRAM-to-VRAM PCIe P2P (`DeviceLocal`).
            match try_p2p_ring(ranks, alloc_bytes, P2pPlacement::DeviceLocal) {
                Ok((ex, imp)) => {
                    exports = ex;
                    imported = imp;
                    p2p_placement = Some(P2pPlacement::DeviceLocal);
                }
                Err(vram_err) => {
                    // Tier 2: zero-CPU-copy shared system-memory `dma-buf` (`HostSysmem`).
                    match try_p2p_ring(ranks, alloc_bytes, P2pPlacement::HostSysmem) {
                        Ok((ex, imp)) => {
                            exports = ex;
                            imported = imp;
                            p2p_placement = Some(P2pPlacement::HostSysmem);
                            tracing::info!(
                                "tp all-reduce: direct VRAM P2P rejected ({vram_err}); \
                                 using shared sysmem dma-buf"
                            );
                        }
                        Err(sysmem_err) => {
                            tracing::warn!(
                                "tp all-reduce: direct VRAM P2P failed ({vram_err}); \
                                 shared sysmem dma-buf fallback also failed ({sysmem_err}); \
                                 host bounce"
                            );
                        }
                    }
                }
            }
        }
        let p2p_ok = p2p_placement.is_some();

        // Reusable per-rank publish fences for P2P F32 mode (sliced host waits before
        // gather+reduce so no cross-device wait is ever pending on a lost rank).
        let mut pub_fences = Vec::new();
        if p2p_ok && w > 1 && wire_dtype == AllReduceDType::F32 {
            pub_fences.reserve(w);
            for rank in ranks {
                pub_fences.push(rank.tp_create_fence()?);
            }
        }
        let mode = if !p2p_ok {
            AllReduceMode::Host
        } else {
            AllReduceMode::P2pHostFence
        };
        if w > 1 {
            let sync = match mode {
                AllReduceMode::P2pSemaphore | AllReduceMode::P2pHostFence => {
                    "host-fence (sliced publish-fence wait)"
                }
                AllReduceMode::Host => "host-bounce (no cross-device dma-buf)",
            };
            let data = match p2p_placement {
                Some(P2pPlacement::DeviceLocal) => "direct VRAM P2P dma-buf",
                Some(P2pPlacement::HostSysmem) => "shared sysmem dma-buf",
                None => "host bounce (RAM)",
            };
            tracing::info!(
                "tp all-reduce: {w}-way, {wb} wire bytes/boundary ({wire_dtype}, {bytes} f32 bytes) \
                 — data path: {data}, cross-device sync: {sync}"
            );
        }

        // ── per-rank scratches (hold each peer's partial in wire_dtype before the f32 sum) ─────
        let mut scratch: Vec<Vec<Option<Box<dyn Buffer>>>> = Vec::with_capacity(w);
        #[expect(
            clippy::needless_range_loop,
            reason = "r indexes ranks and names the row"
        )]
        for r in 0..w {
            let mut row = Vec::with_capacity(w);
            for p in 0..w {
                if p == r {
                    row.push(None);
                } else {
                    row.push(Some(ranks[r].alloc(alloc_bytes, BufferUsage::Activations)?));
                }
            }
            scratch.push(row);
        }

        // Host-bounce half-precision staging buffer per producer rank (only when Host + half wire).
        let mut host_staging: Vec<Option<Box<dyn Buffer>>> = Vec::with_capacity(w);
        for rank in ranks {
            if !p2p_ok && w > 1 && wire_dtype != AllReduceDType::F32 {
                host_staging.push(Some(rank.alloc(alloc_bytes, BufferUsage::Activations)?));
            } else {
                host_staging.push(None);
            }
        }

        Ok(Self {
            mode,
            p2p_placement,
            wire_dtype,
            wire_bytes: wb,
            elems,
            imported,
            exports,
            scratch,
            host_staging,
            pub_fences,
            host_bufs: (0..w).map(|_| RwLock::new(vec![0u8; wb])).collect(),
            reduce_lock: Mutex::new(()),
            poison: OnceLock::new(),
        })
    }

    /// All-reduce: `bufs[r]` holds rank `r`'s partial on entry; on return every `bufs[r]` holds the
    /// full sum `Σ_r bufs[r]`. `elems` is the live element count (`<= self.elems`; a smaller live
    /// count than the allocated boundary would need a smaller Add — v1 keeps them equal).
    pub fn reduce(
        &self,
        ranks: &[VulkanBackend],
        bufs: &[Box<dyn Buffer>],
        elems: usize,
    ) -> Result<()> {
        let _guard = self
            .reduce_lock
            .lock()
            .expect("allreduce reduce lock poisoned");
        self.live()?;
        if elems != self.elems {
            return Err(be(format!(
                "tp all-reduce: live elems {elems} != transport elems {} (boundary size must match \
                 the transport's configured boundary)",
                self.elems
            )));
        }
        let w = ranks.len();
        if w == 1 {
            return Ok(()); // world=1: the partial IS the full sum, nothing to reduce.
        }
        if w != self.scratch.len() {
            return Err(be(format!(
                "tp all-reduce: rank count {w} != transport rank count {}",
                self.scratch.len()
            )));
        }
        if bufs.len() != w {
            return Err(be(format!(
                "tp all-reduce: buffer count {} != rank count {w}",
                bufs.len()
            )));
        }
        match self.mode {
            AllReduceMode::P2pSemaphore | AllReduceMode::P2pHostFence => {
                if self.wire_dtype == AllReduceDType::F32 {
                    self.reduce_p2p_fenced(ranks, bufs)
                } else {
                    self.reduce_p2p_cast(ranks, bufs)
                }
            }
            AllReduceMode::Host => {
                for (r, rank) in ranks.iter().enumerate() {
                    if let Err(e) = rank.shared.live() {
                        return Err(self.poison_with(format!(
                            "tp all-reduce: rank {r} is already poisoned: {e}"
                        )));
                    }
                }
                self.reduce_host(ranks, bufs)
            }
        }
    }

    /// Half-precision (`F16` / `Bf16`) P2P all-reduce: each rank casts its f32 partial directly
    /// into its half-size exported dma-buf and releases ownership to `QUEUE_FAMILY_EXTERNAL` in
    /// parallel (with bounded per-rank fence waits), then once every publish completes cleanly,
    /// each rank acquires peer exports, copies `wire_bytes` (`elems * 2`) into local half
    /// scratches, and accumulates in `F32` in exact ascending peer order.
    fn reduce_p2p_cast(&self, ranks: &[VulkanBackend], bufs: &[Box<dyn Buffer>]) -> Result<()> {
        let w = ranks.len();
        for (r, rank) in ranks.iter().enumerate() {
            if let Err(e) = rank.shared.live() {
                return Err(
                    self.poison_with(format!("tp all-reduce: rank {r} is already poisoned: {e}"))
                );
            }
        }
        if let Err(msg) = crate::multi::run_ranks_parallel(w, |r| {
            let ex = self.exports[r]
                .as_ref()
                .expect("P2P mode exports every producer");
            ranks[r]
                .tp_publish_cast(bufs[r].as_ref(), ex.buffer(), self.elems, self.wire_dtype)
                .map_err(|e| format!("tp all-reduce (publish cast) on rank {r} failed: {e}"))
        }) {
            return Err(self.poison_with(msg));
        }
        if let Err(msg) = crate::multi::run_ranks_parallel(w, |r| {
            let copies: Vec<(&dyn Buffer, &dyn Buffer, usize)> = peer_ranks(r, w)
                .map(|p| {
                    let imp = self.imported[r][p]
                        .as_deref()
                        .expect("P2P mode imports every peer");
                    let sc = self.scratch[r][p]
                        .as_deref()
                        .expect("every rank and peer has a scratch buffer");
                    (imp, sc, self.wire_bytes)
                })
                .collect();
            ranks[r]
                .tp_gather_and_reduce(&copies, bufs[r].as_ref(), self.elems, self.wire_dtype)
                .map_err(|e| format!("tp all-reduce (gather+reduce) on rank {r} failed: {e}"))
        }) {
            return Err(self.poison_with(msg));
        }
        Ok(())
    }

    /// P2P data path ordered by host-waited publish fences: submit every rank's publish copy with a
    /// fence, wait for all publish fences on the host in slices up to the bound, and ONLY then run
    /// every rank's fused gather+reduce (`QUEUE_FAMILY_EXTERNAL` acquire + peer copies +
    /// `TRANSFER_WRITE -> COMPUTE_SHADER` barrier + ascending peer-order `add` chain) in parallel
    /// with a single bounded fence wait per rank.
    fn reduce_p2p_fenced(&self, ranks: &[VulkanBackend], bufs: &[Box<dyn Buffer>]) -> Result<()> {
        if ranks.len() != self.pub_fences.len() {
            return Err(be(format!(
                "tp all-reduce: rank count {} != transport rank count {}",
                ranks.len(),
                self.pub_fences.len()
            )));
        }
        let world = VulkanP2pWorld {
            ar: self,
            ranks,
            bufs,
        };
        self.reduce_p2p_with(&world)
    }

    /// Run the P2P publish -> sliced host wait -> parallel fused gather+reduce state machine
    /// against `world`, poisoning `self` and naming the offending rank on any submit/wait/reset or
    /// gather+reduce failure or timeout.
    fn reduce_p2p_with<W: P2pWorld>(&self, world: &W) -> Result<()> {
        self.live()?;
        let w = world.world_size();
        for r in 0..w {
            if let Err(e) = world.check_rank_live(r) {
                return Err(
                    self.poison_with(format!("tp all-reduce: rank {r} is already poisoned: {e}"))
                );
            }
        }
        self.run_publish_phase(world)?;
        if let Err(msg) = crate::multi::run_ranks_parallel(w, |r| {
            world
                .gather_and_reduce(r)
                .map_err(|e| format!("tp all-reduce (gather+reduce) on rank {r} failed: {e}"))
        }) {
            return Err(self.poison_with(msg));
        }
        Ok(())
    }

    /// Submit the publish phase across all ranks, wait on their fences in slices up to
    /// `world.bound()`, free/reset only cleanly completed ranks, and poison on any failure or
    /// timeout.
    fn run_publish_phase<W: P2pWorld>(&self, world: &W) -> Result<()> {
        let w = world.world_size();
        let bound = world.bound();
        let mut cmds: Vec<Option<W::Cmd>> = (0..w).map(|_| None).collect();
        let mut submit_err: Option<(usize, Error)> = None;

        for (r, slot) in cmds.iter_mut().enumerate() {
            match world.submit_publish(r) {
                Ok(cmd) => *slot = Some(cmd),
                Err(e) => {
                    submit_err = Some((r, e));
                    break;
                }
            }
        }

        // Wait in slices for every rank that DID submit so its command buffer finishes before it
        // is freed (or is leaked if its wait fails/times out).
        let mut completed = vec![false; w];
        let mut polled_out = vec![false; w];
        for (r, slot) in cmds.iter().enumerate() {
            if slot.is_none() {
                polled_out[r] = true;
            }
        }

        let mut wait_errs: Vec<(usize, vk::Result, Duration)> = Vec::new();
        let t0 = Instant::now();
        while polled_out.iter().any(|&p| !p) {
            let mut progressed = false;
            for r in 0..w {
                if polled_out[r] {
                    continue;
                }
                let slice = match bound {
                    Some(b) => {
                        let elapsed = t0.elapsed();
                        if elapsed >= b {
                            Duration::ZERO
                        } else {
                            WAIT_SLICE.min(b - elapsed)
                        }
                    }
                    None => WAIT_SLICE,
                };
                match world.wait_publish_slice(r, slice) {
                    Ok(true) => {
                        completed[r] = true;
                        polled_out[r] = true;
                        progressed = true;
                    }
                    Ok(false) => {}
                    Err(e) => {
                        polled_out[r] = true;
                        wait_errs.push((r, e, t0.elapsed()));
                        progressed = true;
                    }
                }
            }
            if let Some(b) = bound
                && t0.elapsed() >= b
                && !progressed
            {
                break;
            }
        }

        let waited = t0.elapsed();
        let timeout_ranks: Vec<usize> = cmds
            .iter()
            .enumerate()
            .filter_map(|(r, slot)| {
                (slot.is_some() && !completed[r] && !polled_out[r]).then_some(r)
            })
            .collect();

        // Free ONLY commands on ranks that completed cleanly; reset their fences for reuse.
        let mut reset_err: Option<(usize, Error)> = None;
        for (r, slot) in cmds.into_iter().enumerate() {
            let Some(cmd) = slot else {
                continue;
            };
            if completed[r] {
                world.free_publish_cmd(r, cmd);
                if let Err(e) = world.reset_publish_fence(r) {
                    reset_err.get_or_insert((r, e));
                }
            }
        }

        // Poison every rank whose wait failed or timed out before checking `submit_err` so every
        // failed/hung rank's backend drops/leaks cleanly without re-waiting on a dead GPU.
        let mut first_wait_err: Option<(usize, Error)> = None;
        for (r, result, err_waited) in wait_errs {
            let err = world.poison_publish_rank(r, result, err_waited, bound);
            first_wait_err.get_or_insert((r, err));
        }
        let mut first_timeout_err: Option<Error> = None;
        for r in timeout_ranks {
            let err = world.poison_publish_rank(r, vk::Result::TIMEOUT, waited, bound);
            first_timeout_err.get_or_insert(err);
        }

        if let Some((r, e)) = submit_err {
            return Err(self.poison_with(format!(
                "tp all-reduce (publish) submit on rank {r} failed: {e}"
            )));
        }
        if let Some((r, err)) = first_wait_err {
            return Err(self.poison_with(format!(
                "tp all-reduce (publish) wait on rank {r} failed: {err}"
            )));
        }
        if let Some(err) = first_timeout_err {
            return Err(self.poison_with(format!("tp all-reduce (publish) timed out: {err}")));
        }
        if let Some((r, e)) = reset_err {
            return Err(self.poison_with(format!(
                "tp all-reduce (publish) fence reset on rank {r} failed: {e}"
            )));
        }
        Ok(())
    }

    /// Host-bounce fallback: download each producer's partial through host RAM ONCE concurrently
    /// across ranks, then upload each producer's bytes to every peer's scratch concurrently across
    /// destination ranks, then run the ascending peer-order Add reduction concurrently. Same
    /// summed bytes and exact ascending peer order, so the reduced value is unchanged.
    fn reduce_host(&self, ranks: &[VulkanBackend], bufs: &[Box<dyn Buffer>]) -> Result<()> {
        let w = ranks.len();
        // ── download each producer once (concurrently across ranks) ────────────────────────────
        if let Err(msg) = crate::multi::run_ranks_parallel(w, |p| {
            let mut dst = self.host_bufs[p].write().expect("tp host buf poisoned");
            if self.wire_dtype == AllReduceDType::F32 {
                ranks[p]
                    .download(bufs[p].as_ref(), &mut dst)
                    .map_err(|e| format!("tp all-reduce (host download) on rank {p} failed: {e}"))
            } else {
                let stage = self.host_staging[p]
                    .as_deref()
                    .expect("host half-precision mode allocates per-rank staging");
                ranks[p]
                    .tp_cast_to_wire(bufs[p].as_ref(), stage, self.elems, self.wire_dtype)
                    .map_err(|e| format!("tp all-reduce (host cast) on rank {p} failed: {e}"))?;
                ranks[p]
                    .download(stage, &mut dst)
                    .map_err(|e| format!("tp all-reduce (host download) on rank {p} failed: {e}"))
            }
        }) {
            return Err(self.poison_with(msg));
        }
        // ── fan each producer's bytes out to every other rank's scratch (concurrently per rank) ─
        let guards: Vec<_> = self
            .host_bufs
            .iter()
            .map(|b| b.read().expect("tp host buf poisoned"))
            .collect();
        let upload_res = crate::multi::run_ranks_parallel(w, |r| {
            for p in peer_ranks(r, w) {
                let sc = self.scratch[r][p]
                    .as_ref()
                    .expect("every rank and peer has a scratch buffer");
                ranks[r]
                    .upload(sc.as_ref(), &guards[p])
                    .map_err(|e| format!("tp all-reduce (host upload) on rank {r} failed: {e}"))?;
            }
            Ok(())
        });
        drop(guards);
        if let Err(msg) = upload_res {
            return Err(self.poison_with(msg));
        }
        self.run_reduce_scratches(ranks, bufs)
    }

    /// Run each rank's ascending peer-order Add reduction concurrently: `bufs[r] += Σ scratch[r][p]`.
    fn run_reduce_scratches(
        &self,
        ranks: &[VulkanBackend],
        bufs: &[Box<dyn Buffer>],
    ) -> Result<()> {
        let w = ranks.len();
        if let Err(msg) = crate::multi::run_ranks_parallel(w, |r| {
            let scratches: Vec<&dyn Buffer> = peer_ranks(r, w)
                .map(|p| {
                    self.scratch[r][p]
                        .as_deref()
                        .expect("every rank and peer has a scratch buffer")
                })
                .collect();
            ranks[r]
                .tp_reduce_scratches(&scratches, bufs[r].as_ref(), self.elems, self.wire_dtype)
                .map_err(|e| format!("tp all-reduce (reduce) on rank {r} failed: {e}"))
        }) {
            return Err(self.poison_with(msg));
        }
        Ok(())
    }
}

/// Ascending peer rank indices for `rank` in a world of size `world` (every `p in 0..world`
/// except `rank`). Used by gather, host-bounce upload, and the Add reduction so every rank sums
/// `own + Σ_{p != rank} peer[p]` in the same deterministic ascending peer order.
fn peer_ranks(rank: usize, world: usize) -> impl Iterator<Item = usize> {
    (0..world).filter(move |&p| p != rank)
}

/// Rank-level operations for the sliced-fence P2P all-reduce coordinator (`AllReduce::reduce_p2p_with`).
/// Split behind a trait so the production publish -> sliced-wait -> parallel fused gather+reduce
/// state machine, poisoning, command-buffer leak-on-failure, and non-hanging drop run in unit
/// tests without needing two physical GPUs.
trait P2pWorld: Sync {
    type Cmd;
    fn world_size(&self) -> usize;
    fn bound(&self) -> Option<Duration>;
    fn check_rank_live(&self, rank: usize) -> Result<()>;
    fn submit_publish(&self, rank: usize) -> Result<Self::Cmd>;
    fn wait_publish_slice(
        &self,
        rank: usize,
        slice: Duration,
    ) -> std::result::Result<bool, vk::Result>;
    fn reset_publish_fence(&self, rank: usize) -> Result<()>;
    fn free_publish_cmd(&self, rank: usize, cmd: Self::Cmd);
    fn poison_publish_rank(
        &self,
        rank: usize,
        result: vk::Result,
        waited: Duration,
        bound: Option<Duration>,
    ) -> Error;
    fn gather_and_reduce(&self, rank: usize) -> Result<()>;
}

/// Tightest finite GPU wait bound across `ranks`, or `None` when every rank is configured with `0`
/// (wait forever).
fn world_wait_bound(ranks: &[VulkanBackend]) -> Option<Duration> {
    let mut min_ns: Option<u64> = None;
    for r in ranks {
        let ns = r.shared.wait_timeout_ns();
        if ns != u64::MAX {
            min_ns = Some(min_ns.map_or(ns, |m| m.min(ns)));
        }
    }
    min_ns.map(Duration::from_nanos)
}

struct VulkanP2pWorld<'a> {
    ar: &'a AllReduce,
    ranks: &'a [VulkanBackend],
    bufs: &'a [Box<dyn Buffer>],
}

impl P2pWorld for VulkanP2pWorld<'_> {
    type Cmd = vk::CommandBuffer;

    fn world_size(&self) -> usize {
        self.ranks.len()
    }

    fn bound(&self) -> Option<Duration> {
        world_wait_bound(self.ranks)
    }

    fn check_rank_live(&self, rank: usize) -> Result<()> {
        self.ranks[rank].shared.live()
    }

    fn submit_publish(&self, rank: usize) -> Result<Self::Cmd> {
        let ex = self.ar.exports[rank]
            .as_ref()
            .expect("P2P mode exports every producer");
        self.ranks[rank].tp_submit_publish_fenced(
            self.bufs[rank].as_ref(),
            ex.buffer(),
            self.ar.wire_bytes,
            &self.ar.pub_fences[rank],
        )
    }

    fn wait_publish_slice(
        &self,
        rank: usize,
        slice: Duration,
    ) -> std::result::Result<bool, vk::Result> {
        self.ranks[rank].tp_wait_fence_slice(&self.ar.pub_fences[rank], slice)
    }

    fn reset_publish_fence(&self, rank: usize) -> Result<()> {
        let what = format!("tensor-parallel publish on rank {rank}");
        self.ranks[rank].tp_reset_fence(&self.ar.pub_fences[rank], &what)
    }

    fn free_publish_cmd(&self, rank: usize, cmd: Self::Cmd) {
        // SAFETY: `rank` recorded and submitted `cmd`, frees it only here, and its fence just
        // signalled (`completed[rank] == true`).
        unsafe { self.ranks[rank].tp_free_cmds(&[cmd]) };
    }

    fn poison_publish_rank(
        &self,
        rank: usize,
        result: vk::Result,
        waited: Duration,
        bound: Option<Duration>,
    ) -> Error {
        let bound_ns = bound.map(|d| d.as_nanos().min(u64::MAX as u128) as u64);
        let what = format!("tensor-parallel publish on rank {rank}");
        self.ranks[rank].tp_poison_wait(result, waited, bound_ns, &self.ar.pub_fences[rank], &what)
    }

    fn gather_and_reduce(&self, rank: usize) -> Result<()> {
        let w = self.ranks.len();
        let copies: Vec<(&dyn Buffer, &dyn Buffer, usize)> = peer_ranks(rank, w)
            .map(|p| {
                let imp = self.ar.imported[rank][p]
                    .as_deref()
                    .expect("P2P mode imports every peer");
                let sc = self.ar.scratch[rank][p]
                    .as_deref()
                    .expect("every rank and peer has a scratch buffer");
                (imp, sc, self.ar.wire_bytes)
            })
            .collect();
        self.ranks[rank].tp_gather_and_reduce(
            &copies,
            self.bufs[rank].as_ref(),
            self.ar.elems,
            self.ar.wire_dtype,
        )
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn dtype_bytes_scalar_floats() {
        assert_eq!(dtype_bytes(DType::F32), 4);
        assert_eq!(dtype_bytes(DType::F16), 2);
        assert_eq!(dtype_bytes(DType::Bf16), 2);
    }

    #[test]
    fn allreduce_elems_f32_ok() {
        // elems derived from the boundary dtype's element size, not a hardwired /4.
        assert_eq!(allreduce_elems(4096, DType::F32).unwrap(), 1024);
        assert_eq!(allreduce_elems(4, DType::F32).unwrap(), 1);
    }

    #[test]
    fn allreduce_elems_rejects_zero_and_unaligned() {
        assert!(allreduce_elems(0, DType::F32).is_err());
        assert!(allreduce_elems(6, DType::F32).is_err()); // not a multiple of 4
    }

    #[test]
    fn allreduce_elems_rejects_non_f32_boundary() {
        // An f16 boundary is cleanly rejected at construction (the reduce Add chain is f32-only) —
        // no longer a mysterious `numel != bytes/4` hard-error inside reduce().
        let err = allreduce_elems(4096, DType::F16).unwrap_err();
        assert!(format!("{err}").contains("f32"), "err was: {err}");
        assert!(allreduce_elems(4096, DType::Bf16).is_err());
    }

    #[test]
    fn uniform_boundary_bytes_agrees_or_rejects() {
        assert_eq!(uniform_boundary_bytes(&[4096, 4096, 4096]).unwrap(), 4096);
        assert_eq!(uniform_boundary_bytes(&[]).unwrap(), 0);
        assert!(uniform_boundary_bytes(&[4096, 2048]).is_err());
    }

    impl AllReduce {
        fn new_for_test() -> Self {
            Self {
                mode: AllReduceMode::P2pHostFence,
                p2p_placement: Some(P2pPlacement::DeviceLocal),
                wire_dtype: AllReduceDType::F32,
                wire_bytes: 64,
                elems: 16,
                imported: Vec::new(),
                exports: Vec::new(),
                scratch: Vec::new(),
                host_staging: Vec::new(),
                pub_fences: Vec::new(),
                host_bufs: Vec::new(),
                reduce_lock: Mutex::new(()),
                poison: OnceLock::new(),
            }
        }
    }

    #[derive(Clone)]
    enum RankPublishHook {
        /// Completes after `polls_until_ready` fence-slice polls.
        Healthy { polls_until_ready: usize },
        /// Skips publish completion and reports `vk::Result::ERROR_DEVICE_LOST` on wait.
        SkipAndFakeDeviceLost,
        /// Fails `submit_publish` directly with `ERROR_DEVICE_LOST`.
        FailSubmitDeviceLost,
        /// Never signals its fence (triggers timeout past the bound).
        HangForever,
        /// Publishes cleanly, then fails during the fused gather+reduce phase.
        FailGatherReduce,
    }

    struct SimRank {
        hook: RankPublishHook,
        polls: usize,
        poisoned: bool,
        pub_pending: bool,
        pub_freed: usize,
        pub_resets: usize,
        gather_reduces: usize,
    }

    struct SimulatedWorld {
        ranks: std::sync::Mutex<Vec<SimRank>>,
        bound: Option<Duration>,
        gather_barrier: Option<std::sync::Barrier>,
        submits: std::sync::atomic::AtomicUsize,
        gathers_submitted: std::sync::atomic::AtomicUsize,
        events: std::sync::Mutex<Vec<String>>,
    }

    impl SimulatedWorld {
        fn new(hooks: Vec<RankPublishHook>, bound: Option<Duration>) -> Self {
            let ranks = hooks
                .into_iter()
                .map(|hook| SimRank {
                    hook,
                    polls: 0,
                    poisoned: false,
                    pub_pending: false,
                    pub_freed: 0,
                    pub_resets: 0,
                    gather_reduces: 0,
                })
                .collect();
            Self {
                ranks: std::sync::Mutex::new(ranks),
                bound,
                gather_barrier: None,
                submits: std::sync::atomic::AtomicUsize::new(0),
                gathers_submitted: std::sync::atomic::AtomicUsize::new(0),
                events: std::sync::Mutex::new(Vec::new()),
            }
        }

        fn with_gather_barrier(mut self) -> Self {
            let w = self.ranks.lock().expect("ranks lock").len();
            self.gather_barrier = Some(std::sync::Barrier::new(w));
            self
        }
    }

    impl Drop for SimulatedWorld {
        fn drop(&mut self) {
            // Non-poisoned ranks must have no pending unwaited work at drop; poisoned ranks leak
            // cleanly instead of waiting on a dead device.
            let ranks = self
                .ranks
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            for (r, rank) in ranks.iter().enumerate() {
                if !rank.poisoned {
                    assert!(
                        !rank.pub_pending,
                        "healthy rank {r} dropped with pending publish"
                    );
                }
            }
        }
    }

    impl P2pWorld for SimulatedWorld {
        type Cmd = usize;

        fn world_size(&self) -> usize {
            self.ranks.lock().expect("ranks lock").len()
        }

        fn bound(&self) -> Option<Duration> {
            self.bound
        }

        fn check_rank_live(&self, rank: usize) -> Result<()> {
            if self.ranks.lock().expect("ranks lock")[rank].poisoned {
                return Err(be(format!("rank {rank} is poisoned")));
            }
            Ok(())
        }

        fn submit_publish(&self, rank: usize) -> Result<Self::Cmd> {
            self.submits
                .fetch_add(1, std::sync::atomic::Ordering::Relaxed);
            let mut ranks = self.ranks.lock().expect("ranks lock");
            let r = &mut ranks[rank];
            if matches!(r.hook, RankPublishHook::FailSubmitDeviceLost) {
                r.poisoned = true;
                self.events
                    .lock()
                    .expect("events lock")
                    .push(format!("submit_fail:publish:{rank}"));
                return Err(be(format!(
                    "queue_submit: {:?}",
                    vk::Result::ERROR_DEVICE_LOST
                )));
            }
            r.pub_pending = true;
            self.events
                .lock()
                .expect("events lock")
                .push(format!("submit:publish:{rank}"));
            Ok(rank)
        }

        fn wait_publish_slice(
            &self,
            rank: usize,
            slice: Duration,
        ) -> std::result::Result<bool, vk::Result> {
            let mut ranks = self.ranks.lock().expect("ranks lock");
            let r = &mut ranks[rank];
            r.polls += 1;
            match r.hook {
                RankPublishHook::Healthy { polls_until_ready } => {
                    if r.polls >= polls_until_ready {
                        r.pub_pending = false;
                        self.events
                            .lock()
                            .expect("events lock")
                            .push(format!("ready:publish:{rank}"));
                        Ok(true)
                    } else {
                        drop(ranks);
                        if !slice.is_zero() {
                            std::thread::sleep(slice);
                        }
                        Ok(false)
                    }
                }
                RankPublishHook::FailGatherReduce => {
                    r.pub_pending = false;
                    self.events
                        .lock()
                        .expect("events lock")
                        .push(format!("ready:publish:{rank}"));
                    Ok(true)
                }
                RankPublishHook::SkipAndFakeDeviceLost => Err(vk::Result::ERROR_DEVICE_LOST),
                RankPublishHook::FailSubmitDeviceLost => unreachable!("submit failed"),
                RankPublishHook::HangForever => {
                    drop(ranks);
                    if !slice.is_zero() {
                        std::thread::sleep(slice);
                    }
                    Ok(false)
                }
            }
        }

        fn reset_publish_fence(&self, rank: usize) -> Result<()> {
            self.ranks.lock().expect("ranks lock")[rank].pub_resets += 1;
            Ok(())
        }

        fn free_publish_cmd(&self, rank: usize, cmd: Self::Cmd) {
            assert_eq!(cmd, rank);
            self.ranks.lock().expect("ranks lock")[rank].pub_freed += 1;
        }

        fn poison_publish_rank(
            &self,
            rank: usize,
            result: vk::Result,
            waited: Duration,
            _bound: Option<Duration>,
        ) -> Error {
            self.ranks.lock().expect("ranks lock")[rank].poisoned = true;
            be(format!(
                "rank {rank} publish failed after {waited:?}: {result:?}"
            ))
        }

        fn gather_and_reduce(&self, rank: usize) -> Result<()> {
            self.submits
                .fetch_add(1, std::sync::atomic::Ordering::Relaxed);
            self.gathers_submitted
                .fetch_add(1, std::sync::atomic::Ordering::Relaxed);
            if let Some(ref barrier) = self.gather_barrier {
                barrier.wait();
            }
            let mut ranks = self.ranks.lock().expect("ranks lock");
            let r = &mut ranks[rank];
            self.events
                .lock()
                .expect("events lock")
                .push(format!("submit:gather_reduce:{rank}"));
            if matches!(r.hook, RankPublishHook::FailGatherReduce) {
                r.poisoned = true;
                return Err(be(format!(
                    "rank {rank} gather+reduce: {:?}",
                    vk::Result::ERROR_DEVICE_LOST
                )));
            }
            r.gather_reduces += 1;
            Ok(())
        }
    }

    #[test]
    fn skipping_one_ranks_publish_and_faking_device_lost_poisons_world_and_drops_cleanly() {
        let ar = AllReduce::new_for_test();
        let world = SimulatedWorld::new(
            vec![
                RankPublishHook::Healthy {
                    polls_until_ready: 1,
                },
                RankPublishHook::SkipAndFakeDeviceLost,
            ],
            Some(Duration::from_secs(5)),
        );

        let t0 = Instant::now();
        let err = ar
            .reduce_p2p_with(&world)
            .expect_err("lost rank must fail all-reduce")
            .to_string();
        assert!(
            t0.elapsed() < Duration::from_millis(250),
            "took {:?}",
            t0.elapsed()
        );
        assert!(err.contains("rank 1"), "{err}");
        assert!(err.contains("DEVICE_LOST"), "{err}");
        assert!(ar.poisoned());
        assert_eq!(
            world
                .gathers_submitted
                .load(std::sync::atomic::Ordering::Relaxed),
            0,
            "no gather (cross-device wait) may be submitted after publish failure"
        );

        {
            let ranks = world.ranks.lock().expect("ranks lock");
            assert!(!ranks[0].poisoned, "healthy rank 0 stays unpoisoned");
            assert_eq!(ranks[0].pub_freed, 1, "completed rank 0 cmd freed");
            assert_eq!(ranks[0].pub_resets, 1, "completed rank 0 fence reset");
            assert!(ranks[1].poisoned, "lost rank 1 is poisoned");
            assert_eq!(ranks[1].pub_freed, 0, "lost rank 1 cmd leaked");
            assert_eq!(ranks[1].pub_resets, 0, "lost rank 1 fence not reset");
        }

        // Subsequent calls fail fast without touching any rank.
        let submits_before = world.submits.load(std::sync::atomic::Ordering::Relaxed);
        let t1 = Instant::now();
        let again = ar
            .reduce_p2p_with(&world)
            .expect_err("poisoned world must fail fast")
            .to_string();
        assert_eq!(again, err);
        assert!(t1.elapsed() < Duration::from_millis(10));
        assert_eq!(
            world.submits.load(std::sync::atomic::Ordering::Relaxed),
            submits_before
        );

        // Dropping the world completes cleanly without hanging.
        let t2 = Instant::now();
        drop(ar);
        drop(world);
        assert!(t2.elapsed() < Duration::from_millis(50));
    }

    #[test]
    fn hung_rank_publish_times_out_within_bound_poisons_world_and_drops_cleanly() {
        let ar = AllReduce::new_for_test();
        let bound = Duration::from_millis(25);
        let world = SimulatedWorld::new(
            vec![
                RankPublishHook::Healthy {
                    polls_until_ready: 1,
                },
                RankPublishHook::HangForever,
            ],
            Some(bound),
        );

        let t0 = Instant::now();
        let err = ar
            .reduce_p2p_with(&world)
            .expect_err("hung rank must time out")
            .to_string();
        let elapsed = t0.elapsed();
        assert!(
            elapsed >= Duration::from_millis(20) && elapsed < Duration::from_millis(250),
            "unexpected wait duration: {elapsed:?}"
        );
        assert!(err.contains("rank 1"), "{err}");
        assert!(
            err.contains("TIMEOUT") || err.contains("timed out"),
            "{err}"
        );
        assert!(ar.poisoned());
        assert_eq!(
            world
                .gathers_submitted
                .load(std::sync::atomic::Ordering::Relaxed),
            0
        );

        {
            let ranks = world.ranks.lock().expect("ranks lock");
            assert!(!ranks[0].poisoned);
            assert_eq!(ranks[0].pub_freed, 1);
            assert!(ranks[1].poisoned);
            assert_eq!(ranks[1].pub_freed, 0);
        }

        let t1 = Instant::now();
        drop(ar);
        drop(world);
        assert!(t1.elapsed() < Duration::from_millis(50));
    }

    #[test]
    fn publish_submit_error_drains_earlier_ranks_without_submitting_gathers() {
        let ar = AllReduce::new_for_test();
        let world = SimulatedWorld::new(
            vec![
                RankPublishHook::Healthy {
                    polls_until_ready: 2,
                },
                RankPublishHook::FailSubmitDeviceLost,
                RankPublishHook::Healthy {
                    polls_until_ready: 1,
                },
            ],
            Some(Duration::from_secs(1)),
        );

        let err = ar
            .reduce_p2p_with(&world)
            .expect_err("submit failure must poison")
            .to_string();
        assert!(err.contains("rank 1"), "{err}");
        assert!(ar.poisoned());
        assert_eq!(
            world
                .gathers_submitted
                .load(std::sync::atomic::Ordering::Relaxed),
            0
        );

        let ranks = world.ranks.lock().expect("ranks lock");
        assert_eq!(ranks[0].pub_freed, 1, "rank 0 drained and freed");
        assert!(!ranks[0].poisoned);
        assert!(ranks[1].poisoned);
        assert_eq!(ranks[2].pub_freed, 0, "rank 2 never submitted");
    }

    #[test]
    fn healthy_all_reduce_completes_publish_before_submitting_gather() {
        let ar = AllReduce::new_for_test();
        let world = SimulatedWorld::new(
            vec![
                RankPublishHook::Healthy {
                    polls_until_ready: 3,
                },
                RankPublishHook::Healthy {
                    polls_until_ready: 1,
                },
            ],
            Some(Duration::from_secs(1)),
        );

        ar.reduce_p2p_with(&world).expect("healthy all-reduce");
        assert!(!ar.poisoned());

        let events = world.events.lock().expect("events lock");
        let last_pub_ready = events
            .iter()
            .rposition(|e| e.starts_with("ready:publish:"))
            .expect("publish ready events");
        let first_gat_submit = events
            .iter()
            .position(|e| e.starts_with("submit:gather_reduce:"))
            .expect("gather+reduce submit events");
        assert!(
            last_pub_ready < first_gat_submit,
            "all publish fences must complete before any gather+reduce submit: {events:?}"
        );

        let ranks = world.ranks.lock().expect("ranks lock");
        for (i, r) in ranks.iter().enumerate() {
            assert!(!r.poisoned, "rank {i}");
            assert_eq!(r.pub_freed, 1, "rank {i}");
            assert_eq!(r.pub_resets, 1, "rank {i}");
            assert_eq!(r.gather_reduces, 1, "rank {i}");
        }
    }

    #[test]
    fn gather_and_reduce_runs_ranks_in_parallel_after_publish() {
        let ar = AllReduce::new_for_test();
        let world = SimulatedWorld::new(
            vec![
                RankPublishHook::Healthy {
                    polls_until_ready: 1,
                };
                4
            ],
            Some(Duration::from_secs(1)),
        )
        .with_gather_barrier();

        ar.reduce_p2p_with(&world)
            .expect("parallel fused gather+reduce succeeds across barrier");
        assert!(!ar.poisoned());
        let ranks = world.ranks.lock().expect("ranks lock");
        for (i, r) in ranks.iter().enumerate() {
            assert_eq!(r.pub_freed, 1, "rank {i}");
            assert_eq!(r.gather_reduces, 1, "rank {i}");
        }
    }

    #[test]
    fn gather_and_reduce_failure_poisons_world_and_subsequent_calls_fail_fast() {
        let ar = AllReduce::new_for_test();
        let world = SimulatedWorld::new(
            vec![
                RankPublishHook::Healthy {
                    polls_until_ready: 1,
                },
                RankPublishHook::FailGatherReduce,
                RankPublishHook::Healthy {
                    polls_until_ready: 1,
                },
            ],
            Some(Duration::from_secs(1)),
        );

        let err = ar
            .reduce_p2p_with(&world)
            .expect_err("gather+reduce failure must poison world")
            .to_string();
        assert!(err.contains("rank 1"), "{err}");
        assert!(err.contains("gather+reduce"), "{err}");
        assert!(ar.poisoned());

        {
            let ranks = world.ranks.lock().expect("ranks lock");
            for (i, r) in ranks.iter().enumerate() {
                assert_eq!(r.pub_freed, 1, "rank {i} publish cmd freed");
                assert_eq!(r.pub_resets, 1, "rank {i} publish fence reset");
            }
            assert!(!ranks[0].poisoned);
            assert!(ranks[1].poisoned);
            assert!(!ranks[2].poisoned);
        }

        let submits_before = world.submits.load(std::sync::atomic::Ordering::Relaxed);
        let again = ar
            .reduce_p2p_with(&world)
            .expect_err("poisoned world fails fast")
            .to_string();
        assert_eq!(again, err);
        assert_eq!(
            world.submits.load(std::sync::atomic::Ordering::Relaxed),
            submits_before
        );
    }

    #[test]
    fn peer_ranks_returns_ascending_peers_excluding_self() {
        assert_eq!(peer_ranks(0, 1).collect::<Vec<_>>(), Vec::<usize>::new());
        assert_eq!(peer_ranks(0, 2).collect::<Vec<_>>(), vec![1]);
        assert_eq!(peer_ranks(1, 2).collect::<Vec<_>>(), vec![0]);
        assert_eq!(peer_ranks(0, 4).collect::<Vec<_>>(), vec![1, 2, 3]);
        assert_eq!(peer_ranks(1, 4).collect::<Vec<_>>(), vec![0, 2, 3]);
        assert_eq!(peer_ranks(2, 4).collect::<Vec<_>>(), vec![0, 1, 3]);
        assert_eq!(peer_ranks(3, 4).collect::<Vec<_>>(), vec![0, 1, 2]);
    }

    #[test]
    fn publish_submit_failure_and_drain_device_lost_poisons_both_ranks() {
        let ar = AllReduce::new_for_test();
        let world = SimulatedWorld::new(
            vec![
                RankPublishHook::SkipAndFakeDeviceLost,
                RankPublishHook::FailSubmitDeviceLost,
                RankPublishHook::Healthy {
                    polls_until_ready: 1,
                },
            ],
            Some(Duration::from_secs(1)),
        );

        let err = ar
            .reduce_p2p_with(&world)
            .expect_err("submit failure must poison")
            .to_string();
        assert!(err.contains("rank 1"), "{err}");
        assert!(ar.poisoned());
        assert_eq!(
            world
                .gathers_submitted
                .load(std::sync::atomic::Ordering::Relaxed),
            0
        );

        {
            let ranks = world.ranks.lock().expect("ranks lock");
            assert!(
                ranks[0].poisoned,
                "rank 0 lost during drain must be poisoned"
            );
            assert_eq!(ranks[0].pub_freed, 0, "rank 0 cmd must be leaked");
            assert!(ranks[1].poisoned, "rank 1 submit error must be poisoned");
            assert!(!ranks[2].poisoned, "unsubmitted rank 2 stays unpoisoned");
            assert_eq!(ranks[2].pub_freed, 0);
        }

        let t0 = Instant::now();
        drop(ar);
        drop(world);
        assert!(t0.elapsed() < Duration::from_millis(50));
    }

    #[test]
    fn multiple_ranks_failing_wait_with_device_lost_all_get_poisoned() {
        let ar = AllReduce::new_for_test();
        let world = SimulatedWorld::new(
            vec![
                RankPublishHook::Healthy {
                    polls_until_ready: 1,
                },
                RankPublishHook::SkipAndFakeDeviceLost,
                RankPublishHook::SkipAndFakeDeviceLost,
            ],
            Some(Duration::from_secs(1)),
        );

        let err = ar
            .reduce_p2p_with(&world)
            .expect_err("lost ranks must fail all-reduce")
            .to_string();
        assert!(err.contains("rank 1"), "{err}");
        assert!(err.contains("ERROR_DEVICE_LOST"), "{err}");
        assert!(ar.poisoned());
        assert_eq!(
            world
                .gathers_submitted
                .load(std::sync::atomic::Ordering::Relaxed),
            0
        );

        {
            let ranks = world.ranks.lock().expect("ranks lock");
            assert!(!ranks[0].poisoned, "healthy rank 0 stays unpoisoned");
            assert_eq!(ranks[0].pub_freed, 1, "healthy rank 0 cmd freed");
            assert!(ranks[1].poisoned, "first lost rank 1 must be poisoned");
            assert_eq!(ranks[1].pub_freed, 0);
            assert!(
                ranks[2].poisoned,
                "second lost rank 2 must also be poisoned"
            );
            assert_eq!(ranks[2].pub_freed, 0);
        }

        let t0 = Instant::now();
        drop(ar);
        drop(world);
        assert!(t0.elapsed() < Duration::from_millis(50));
    }

    #[test]
    fn transport_cache_reuses_decode_and_latches_rejected_p2p() {
        let cache: TransportCache<usize> = TransportCache::new(true, ALLREDUCE_CACHE_CAPACITY);
        let mut init_calls: Vec<(usize, bool)> = Vec::new();

        // Step 0: prefill (16 tokens = 131_072 bytes). P2P is probed and rejected → Host mode.
        let prefill = cache
            .get_or_init(131_072, DType::F32, AllReduceDType::F32, |try_p2p| {
                let id = init_calls.len();
                init_calls.push((131_072, try_p2p));
                Ok((id, AllReduceMode::Host))
            })
            .expect("prefill init");
        assert_eq!(*prefill, 0);
        assert_eq!(init_calls, vec![(131_072, true)]);

        // Steps 1..=97: decode (1 token = 8192 bytes). Must initialize ONCE (with try_p2p=false
        // because prefill already latched P2P rejection) and hit the cache on all 96 later tokens.
        let mut first_decode = None;
        for _ in 0..97 {
            let dec = cache
                .get_or_init(8192, DType::F32, AllReduceDType::F32, |try_p2p| {
                    let id = init_calls.len();
                    init_calls.push((8192, try_p2p));
                    Ok((id, AllReduceMode::Host))
                })
                .expect("decode init");
            if let Some(ref prev) = first_decode {
                assert!(
                    Arc::ptr_eq(prev, &dec),
                    "decode must reuse cached transport"
                );
            } else {
                first_decode = Some(dec);
            }
        }
        assert_eq!(
            init_calls,
            vec![(131_072, true), (8192, false)],
            "decode must init once and never re-probe a rejected P2P path"
        );
    }

    #[test]
    fn transport_cache_evicts_lru_while_keeping_hot_decode_entry() {
        let cache: TransportCache<usize> = TransportCache::new(false, 2);
        let inits = std::sync::atomic::AtomicUsize::new(0);
        let get = |bytes: usize| {
            cache
                .get_or_init(bytes, DType::F32, AllReduceDType::F32, |try_p2p| {
                    assert!(!try_p2p);
                    let id = inits.fetch_add(1, Ordering::Relaxed) + 1;
                    Ok((id, AllReduceMode::Host))
                })
                .expect("init")
        };

        let dec = get(8192);
        let _pf1 = get(65_536);
        assert_eq!(inits.load(Ordering::Relaxed), 2);

        // Touch decode so it becomes MRU, then insert a new prefill size → evicts 65_536, keeps 8192.
        assert!(Arc::ptr_eq(&dec, &get(8192)));
        let _pf2 = get(131_072);
        assert_eq!(inits.load(Ordering::Relaxed), 3);
        assert!(Arc::ptr_eq(&dec, &get(8192)));
        assert_eq!(inits.load(Ordering::Relaxed), 3);

        // 65_536 was evicted so requesting it again rebuilds it.
        let _pf1_again = get(65_536);
        assert_eq!(inits.load(Ordering::Relaxed), 4);
    }

    #[test]
    fn wire_bytes_halves_for_f16_and_bf16_and_pads_odd_allocs() {
        assert_eq!(wire_bytes(1024, AllReduceDType::F32).unwrap(), 4096);
        assert_eq!(wire_bytes(1024, AllReduceDType::F16).unwrap(), 2048);
        assert_eq!(wire_bytes(1024, AllReduceDType::Bf16).unwrap(), 2048);

        assert_eq!(wire_alloc_bytes(1024, AllReduceDType::F32).unwrap(), 4096);
        assert_eq!(wire_alloc_bytes(1024, AllReduceDType::F16).unwrap(), 2048);
        assert_eq!(wire_alloc_bytes(1024, AllReduceDType::Bf16).unwrap(), 2048);

        // Odd element count: wire payload is elems * 2, backing GPU buffer rounds up to 4 bytes
        // for packed uint32 shader loads/stores.
        assert_eq!(wire_bytes(3, AllReduceDType::F16).unwrap(), 6);
        assert_eq!(wire_alloc_bytes(3, AllReduceDType::F16).unwrap(), 8);
        assert_eq!(wire_bytes(3, AllReduceDType::Bf16).unwrap(), 6);
        assert_eq!(wire_alloc_bytes(3, AllReduceDType::Bf16).unwrap(), 8);
        assert_eq!(wire_alloc_bytes(3, AllReduceDType::F32).unwrap(), 12);
    }

    #[test]
    fn transport_cache_separates_entries_by_wire_dtype() {
        let cache: TransportCache<AllReduceDType> =
            TransportCache::new(false, ALLREDUCE_CACHE_CAPACITY);
        let inits = std::sync::atomic::AtomicUsize::new(0);
        let get = |wd: AllReduceDType| {
            cache
                .get_or_init(8192, DType::F32, wd, |_| {
                    inits.fetch_add(1, Ordering::Relaxed);
                    Ok((wd, AllReduceMode::Host))
                })
                .expect("init")
        };

        let f32_entry = get(AllReduceDType::F32);
        let f16_entry = get(AllReduceDType::F16);
        let bf16_entry = get(AllReduceDType::Bf16);
        assert_eq!(inits.load(Ordering::Relaxed), 3);
        assert_eq!(*f32_entry, AllReduceDType::F32);
        assert_eq!(*f16_entry, AllReduceDType::F16);
        assert_eq!(*bf16_entry, AllReduceDType::Bf16);

        // Repeating each wire dtype hits its own cached entry.
        assert!(Arc::ptr_eq(&f32_entry, &get(AllReduceDType::F32)));
        assert!(Arc::ptr_eq(&f16_entry, &get(AllReduceDType::F16)));
        assert!(Arc::ptr_eq(&bf16_entry, &get(AllReduceDType::Bf16)));
        assert_eq!(inits.load(Ordering::Relaxed), 3);
    }

    #[test]
    fn allreduce_cache_propagates_configured_wire_dtype() {
        assert_eq!(
            AllReduceCache::new(true, AllReduceDType::F32).wire_dtype(),
            AllReduceDType::F32
        );
        assert_eq!(
            AllReduceCache::new(true, AllReduceDType::F16).wire_dtype(),
            AllReduceDType::F16
        );
        assert_eq!(
            AllReduceCache::new(false, AllReduceDType::Bf16).wire_dtype(),
            AllReduceDType::Bf16
        );
    }
}
