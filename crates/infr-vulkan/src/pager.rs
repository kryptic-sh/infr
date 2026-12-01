//! GPU-resident paged weight cache: wraps `infr_core::pager::Pager`'s host-side LRU bookkeeping
//! with a fixed-slot VRAM arena, a small host-writable/GPU-readable LUT buffer, and upload
//! machinery through a caller-supplied REUSED pinned staging buffer (validated by
//! `tests/bandwidth_probe.rs` — a fresh staging buffer per call roughly halves throughput; see
//! that test's `fresh` vs `combined` columns. On this box the device-copy phase itself is nearly
//! free — ReBAR puts the staging buffer in device-local host-visible VRAM, so the bottleneck is
//! the host memcpy into it, not the subsequent `vkCmdCopyBuffer`).
//!
//! # Design (block-agnostic core, MoE plugs in today)
//! [`GpuPager`] only knows about uniform `slot_bytes`-sized blocks keyed by an opaque
//! `infr_core::pager::BlockId` — it has no idea a block is "an expert". The MoE integration
//! (`infr-llama`'s seam / this crate's `adapter.rs`) packs a `BlockId` from `(layer, role,
//! expert_id)` and stages it through [`MoePagerSession::stage_role`] (a recorded ring→arena copy
//! per miss, [`GpuPager::touch_staged`]) before dispatching the id-indexed GEMV/GEMM through the
//! LUT hop (the `PAGED` branch in `shaders/native_gemv_id.comp` / `native_gemv_id_multi.comp`:
//! `slot = lut[ids[slot]]`, scaled onto the arena's 64-bit device address as
//! `arena_addr + slot * slot_bytes` — see the `lut_host` field's doc and
//! `shaders/native_weight_addr.glsl`). A FUTURE dense layer-streaming policy
//! (NOT implemented here — see the task doc) would reuse this exact struct with `BlockId =
//! layer_idx`, `slot_bytes` = one layer's weight size, and a schedule-driven (not LRU) `touch`
//! order (a dense decode visits layers in a fixed known order, so it can exact-prefetch layer
//! `l+1` while `l` runs) — nothing in the arena/LUT/upload core below assumes MoE or LRU.
//!
//! # LUT
//! The host keeps an `n_blocks`-entry mirror of per-block resident SLOT INDICES
//! (`infr_core::pager::NOT_RESIDENT` for an absent block). The paged EXECUTION path never reads a
//! live device LUT: each (layer, role) batch freezes its `n_expert`-entry window into the
//! session's append-only LUT tape ([`MoePagerSession::lut_window`]) at record time, so staging
//! for later layers can keep mutating the mirror while earlier recorded-but-in-flight segments
//! read a consistent view. The classic per-pager device LUT + [`GpuPager::flush_lut`] remain for
//! the standalone [`GpuPager::ensure_resident`] surface, which no production path calls: it is
//! how the paged-kernel parity tests (`tests/pager_*`, `tests/moe_mmq_*`, ...) fill an arena and
//! LUT without a recorder.
//!
//! # Eviction policy
//! Classic LRU for recency-driven touches (decode's routed-only path) plus the scan-resistant
//! cold-end insertion (`infr_core::pager::Pager::touch_cold`) for the batched prefill's
//! full-set sweeps — see that method's doc for why plain LRU is pathological there. A decode layer
//! whose experts are all resident is touched as one block group
//! ([`MoePagerSession::touch_all_hits`]): the recency every expert's MRU touch would give it, at
//! one call per layer and role. llama.cpp
//! issue #20757's SLRU-with-admission remains the documented upgrade if these thrash on an
//! adversarial pattern. A pool with a slot for every expert registered in it never evicts, and
//! there experts no token routed to are filled into free slots
//! ([`MoePagerSession::request_fills`]) so a decode layer becomes wholly resident.
use std::collections::HashMap;
use std::sync::Arc;

use ash::vk;

use infr_core::backend::{Buffer, BufferUsage};
use infr_core::error::Result;
use infr_core::hostpager::HostPager;
use infr_core::pager::trace::{PoolInfo, Tier, TraceFile};
use infr_core::pager::{BlockId, Insert, Pager, PagerStats, Resolution, NOT_RESIDENT};
use infr_core::Backend;

use super::{as_vk_buf, be, VulkanBackend};

/// TEMPORARY diagnosis timers (phone miss-path investigation): cumulative nanoseconds and counts,
/// printed with `paging.stats`. [exec, drain, stage, final_wait] ns; [exec, drain] counts.
pub static DIAG_NS: [std::sync::atomic::AtomicU64; 4] = [
    std::sync::atomic::AtomicU64::new(0),
    std::sync::atomic::AtomicU64::new(0),
    std::sync::atomic::AtomicU64::new(0),
    std::sync::atomic::AtomicU64::new(0),
];
pub static DIAG_N: [std::sync::atomic::AtomicU64; 2] = [
    std::sync::atomic::AtomicU64::new(0),
    std::sync::atomic::AtomicU64::new(0),
];
/// Whether a role's absent experts are read concurrently (see `MoePagerSession::stage_role`).
fn par_read_enabled() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("INFR_PAR_READ").map_or(true, |v| v != "0"))
}
/// On unless `INFR_DIRECT_CACHE=0`: MoE pools streamed from the disk keep their arena host-mapped, and a
/// routed decode miss is read straight into its slot (`GpuPager::touch_direct`) instead of through
/// a buffer, the staging ring and a GPU copy — the way the TurboFieldfare expert cache reads.
fn direct_cache_enabled() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("INFR_DIRECT_CACHE").map_or(true, |v| v != "0"))
}
/// The default of [`protected_fraction`]. Measured on the phone (Gemma 4 26B-A4B, 3500m expert
/// cache, three 200-token answers): 3.9% to 15.7% fewer bytes read than plain LRU, same text.
const DEFAULT_PROTECTED_FRACTION: f64 = 0.7;

/// `INFR_PAGER_SLRU`: the share of each pool's slots kept for blocks used more than once
/// (`infr_core::pager::Pager::set_protected_fraction`). Unset or unparsable is
/// [`DEFAULT_PROTECTED_FRACTION`]; `0` is plain LRU.
fn protected_fraction() -> f64 {
    static F: std::sync::OnceLock<f64> = std::sync::OnceLock::new();
    *F.get_or_init(|| {
        std::env::var("INFR_PAGER_SLRU")
            .ok()
            .and_then(|v| v.parse().ok())
            .unwrap_or(DEFAULT_PROTECTED_FRACTION)
    })
}
pub fn diag_add(i: usize, t: std::time::Instant) {
    DIAG_NS[i].fetch_add(
        t.elapsed().as_nanos() as u64,
        std::sync::atomic::Ordering::Relaxed,
    );
}

/// Validate [`GpuPager::new`]'s block dimensions. Pure (no GPU) so it can be unit-tested and so a
/// bad seam budget (0 slots) or sizing bug (misaligned stride) returns `Err` before any allocation.
fn validate_pager_dims(n_slots: usize, slot_bytes: usize) -> Result<()> {
    if n_slots == 0 {
        return Err(be("GpuPager needs at least one slot"));
    }
    if !slot_bytes.is_multiple_of(4) {
        return Err(be(
            "GpuPager slot_bytes must be u32-aligned (the arena is read as u32 words)",
        ));
    }
    Ok(())
}

/// Apply one LUT-mirror placement to `lut_host`: clear an evicted block's entry to `NOT_RESIDENT`,
/// then record the newly-resident block's SLOT INDEX. Pure over the mirror slice (no `lut_dirty`,
/// no GPU) so the eviction/insert bookkeeping — the one place a wrong LUT entry becomes silent-zero
/// MoE output — is unit-testable. Out-of-range ids are ignored (mirrors the old inline
/// `get_mut(..)` guards). See [`GpuPager::record_placement`].
fn apply_placement(lut_host: &mut [u32], id: BlockId, slot: u32, evicted: Option<u32>) {
    if let Some(e) = evicted {
        if let Some(v) = lut_host.get_mut(e as usize) {
            *v = NOT_RESIDENT;
        }
    }
    if let Some(v) = lut_host.get_mut(id as usize) {
        // Slot index — the shader scales it onto the arena's 64-bit base address (see the
        // `lut_host` field's doc).
        *v = slot;
    }
}

/// Fixed-budget evictable VRAM cache of uniform `slot_bytes` blocks. See the module doc.
pub struct GpuPager {
    pager: Pager,
    slot_bytes: usize,
    /// Device-local arena: `n_slots * slot_bytes`, one contiguous `bufferDeviceAddress` buffer.
    /// Both the MoE pools and the dense-streaming pools allocate this and their paged/streamed
    /// kernels read it through a 64-bit pointer (see [`Self::arena_addr`]) — no
    /// `maxStorageBufferRange` cap.
    arena: Box<dyn Buffer>,
    /// This arena's 64-bit `VkDeviceAddress`. The MoE paged kernels compute a slot's byte address
    /// as `arena_addr + lut[...] * slot_bytes`; the dense streamed kernels take the resident
    /// slot's full base address `arena_addr + slot * slot_bytes` (host-computed in
    /// [`DensePagerSession::stage`]) directly as a push constant.
    arena_addr: u64,
    /// Host-visible LUT mirror (mutated in place, re-uploaded on change) + the device buffer it's
    /// pushed to. `n_blocks` entries, each the resident block's SLOT INDEX
    /// (`infr_core::pager::NOT_RESIDENT` for an absent block). The paged MoE kernels read this slot
    /// index (through the session's frozen tape window) and compute the slot's byte address as
    /// `arena_addr + uint64_t(slot) * slot_bytes` in 64-bit — the multiply that used to wrap u32 in
    /// element space (Scout: 41.9M elements/expert overflowed at slot ≥ ~102, the original
    /// coherent-but-wrong bug) is now done on the device address, so no arena size overflows it.
    /// The dense-streaming pool keeps this mirror coherent but never reads it (its dispatch bakes
    /// the slot into a weight element offset instead).
    lut_host: Vec<u32>,
    lut_dev: Box<dyn Buffer>,
    lut_dirty: bool,
    /// Misses whose ring→arena copy went into the recording `staged_serial` names (a
    /// `Recorder::serial`), which may not have been submitted yet. Their placement is already in
    /// the pager and the LUT mirror, so if that recording is discarded instead,
    /// [`Self::forget_unsubmitted`] must take them back out.
    staged: Vec<BlockId>,
    staged_serial: Option<u64>,
    /// Blocks admitted by [`Self::fill_staged`] — into a free slot, with nothing routed to them —
    /// since construction. Each is also one of the pager's misses.
    fills: u64,
    /// Placement changes since construction (see [`Self::placements`]).
    placements: u64,
}

impl GpuPager {
    /// `n_blocks`: total distinct `BlockId`s that can ever be named (the LUT's fixed size — for
    /// MoE, `n_paged_layers * n_roles * n_experts`). `n_slots`: the VRAM budget in blocks
    /// (`budget_bytes / slot_bytes`, computed by the caller from remaining VRAM — see the
    /// within-batch sizing note on `infr_core::pager::Pager::new`, which applies unchanged here).
    /// `slot_bytes`: one block's PADDED byte size (the largest block the model will ever page —
    /// MoE experts of one model are uniform per role, so this is exact, not a worst-case pad).
    /// Must be u32-aligned (`% 4 == 0`) — the arena is read back a word at a time (see
    /// `shaders/native_weight_addr.glsl`'s `arena_word`).
    ///
    /// The arena always allocates as a `bufferDeviceAddress` buffer, read through a 64-bit
    /// pointer, so it may be as large as VRAM allows — no `maxStorageBufferRange` cap (both the
    /// MoE pools and the dense-streaming pool have taken this path since `36bcbf5`).
    pub fn new(
        vk: &VulkanBackend,
        n_blocks: usize,
        n_slots: usize,
        slot_bytes: usize,
    ) -> Result<Self> {
        Self::with_arena(vk, n_blocks, n_slots, slot_bytes, false)
    }

    /// [`Self::new`] with the arena persistently mapped, so a miss can be read from the disk
    /// straight into its slot ([`Self::touch_direct`]). Meant for unified memory, where the GPU
    /// reads such memory as fast as device-only memory (Adreno 830: 59-60 GB/s either way).
    pub fn new_host_mapped(
        vk: &VulkanBackend,
        n_blocks: usize,
        n_slots: usize,
        slot_bytes: usize,
    ) -> Result<Self> {
        Self::with_arena(vk, n_blocks, n_slots, slot_bytes, true)
    }

    fn with_arena(
        vk: &VulkanBackend,
        n_blocks: usize,
        n_slots: usize,
        slot_bytes: usize,
        host_visible: bool,
    ) -> Result<Self> {
        // Both are reachable from a too-small seam VRAM budget (0 slots) or a sizing bug, i.e.
        // recoverable input — return `Err` rather than aborting the process.
        validate_pager_dims(n_slots, slot_bytes)?;
        // Pointer-addressed: no per-arena binding cap — a pool spans as much VRAM as the budget
        // allows (the alloc-time VRAM budget guard is the only backstop).
        let bytes = n_slots * slot_bytes;
        let (arena, arena_addr) = if host_visible {
            vk.alloc_arena_bda_mapped(bytes)?
        } else {
            vk.alloc_arena_bda(bytes)?
        };
        let lut_dev = vk.alloc_uninit(n_blocks.max(1) * 4, BufferUsage::Staging)?;
        let lut_host = vec![NOT_RESIDENT; n_blocks.max(1)];
        // Seed the device LUT with the same all-absent state (arena/LUT start coherent).
        vk.upload(lut_dev.as_ref(), bytemuck::cast_slice(&lut_host))?;
        let mut pager = Pager::new(n_slots);
        pager.set_protected_fraction(protected_fraction());
        Ok(Self {
            pager,
            slot_bytes,
            arena,
            arena_addr,
            lut_host,
            lut_dev,
            lut_dirty: false,
            staged: Vec::new(),
            staged_serial: None,
            fills: 0,
            placements: 0,
        })
    }

    /// The arena's 64-bit `VkDeviceAddress`. The paged kernels take this as a push constant and
    /// add `lut_slot * slot_bytes` to reach an expert.
    pub fn arena_addr(&self) -> u64 {
        self.arena_addr
    }

    pub fn n_slots(&self) -> usize {
        self.pager.n_slots()
    }

    pub fn slot_bytes(&self) -> usize {
        self.slot_bytes
    }

    pub fn stats(&self) -> PagerStats {
        self.pager.stats()
    }

    /// How many blocks [`Self::fill_staged`] has admitted.
    pub fn fills(&self) -> u64 {
        self.fills
    }

    /// How many times a block was placed in a slot or taken out of one since construction: every
    /// miss that placed its block (and the eviction it made), every miss rolled back because its
    /// bytes could not be produced, and every placement [`Self::forget_unsubmitted`] took back. A
    /// hit changes nothing and does not count. Two equal readings mean every block resident at
    /// the first is still resident in the same slot at the second.
    pub fn placements(&self) -> u64 {
        self.placements
    }

    /// Record this arena's residency calls into `file` (`paging.trace`). Call it before the first
    /// touch — see [`Pager::trace_to`].
    pub fn trace_to(&mut self, file: &Arc<TraceFile>, info: PoolInfo) -> Result<()> {
        Ok(self.pager.trace_to(file, info)?)
    }

    /// Flush this arena's trace, if it has one.
    pub fn flush_trace(&mut self) -> Result<()> {
        Ok(self.pager.flush_trace()?)
    }

    pub fn arena_buffer(&self) -> &dyn Buffer {
        self.arena.as_ref()
    }

    pub fn lut_buffer(&self) -> &dyn Buffer {
        self.lut_dev.as_ref()
    }

    /// Already-resident check with NO mutation and no stats — for a caller that must know whether
    /// a touch WILL miss before making it (whether a ring half has room for the copy, whether a
    /// whole layer is resident).
    pub fn is_resident(&self, id: BlockId) -> bool {
        self.pager.slot_of(id).is_some()
    }

    /// The slot `id` is resident in, with no mutation and no stats; `None` when it is absent.
    pub fn resident_slot(&self, id: BlockId) -> Option<u32> {
        self.pager.slot_of(id)
    }

    /// Group this arena's blocks into runs of `len` (an MoE pool: one layer's experts) — see
    /// `infr_core::pager::Pager::group_by`. Errors instead of panicking when the arena is already
    /// grouped by another length.
    fn group_by(&mut self, len: u32) -> Result<()> {
        match self.pager.group_len() {
            Some(l) if l != len => Err(be(format!(
                "pager: arena blocks are grouped by {l}, cannot also group them by {len}"
            ))),
            _ => {
                self.pager.group_by(len);
                Ok(())
            }
        }
    }

    /// Whether every block of the group starting at `first` is resident, in O(1). The arena must be
    /// grouped (the MoE session groups each pool when it registers a layer).
    pub fn is_group_resident(&self, first: BlockId) -> bool {
        self.pager.group_is_resident(first)
    }

    /// Resolve `id` against the arena and, on a MISS only, stage its bytes: `fill` writes them
    /// into the caller's staging ring at `ring_off`, and the ring→arena slot copy is recorded
    /// through `rec` instead of submitting an immediate one-shot — the caller batches many misses
    /// (and whole layers of compute) into one submission. Returns the ring bytes consumed (0 on a
    /// hit).
    ///
    /// `fill` is the tier the bytes come from, and it runs exactly when the arena misses: a hit
    /// never reaches it. That is what keeps a VRAM hit off the tier below entirely — no disk read
    /// for an expert the host arena does not hold, no host lock, and no host recency or counter
    /// moved by traffic VRAM already served — the same shape [`Self::schedule_staged`] has for
    /// dense blocks. `fill` gets the slot's whole ring region (`slot_bytes`) and writes the block
    /// into its front.
    ///
    /// A miss is all-or-nothing: if `fill` fails (or the region lies outside the ring), the miss
    /// is rolled back before the error returns (the private `fill_or_roll_back`), so the caller
    /// needs no cleanup for this block, whatever it then does with the recording.
    ///
    /// Contract: the ring region `[ring_off, ring_off + slot_bytes)` must stay untouched until
    /// that recording's submit completes (the adapter's fenced ring-half rotation enforces this).
    /// The HOST LUT mirror is updated on a miss; the device-visible copy is the caller's frozen
    /// tape window (see [`MoePagerSession::lut_window`]) — `flush_lut` is NOT required on this
    /// path.
    pub fn touch_staged(
        &mut self,
        rec: &crate::recorder::Recorder<'_>,
        ring: &dyn Buffer,
        ring_off: usize,
        id: BlockId,
        scan: bool,
        fill: impl FnOnce(&mut [u8]) -> Result<()>,
    ) -> Result<usize> {
        // `scan`: full-set sweep (batched prefill's touch-all) → the scan-resistant cold-end
        // policy; otherwise classic LRU (decode's routed-only touches). See
        // `infr_core::pager::Pager::touch_cold`.
        let resolution = if scan {
            self.pager.touch_cold(id)
        } else {
            self.pager.touch(id)
        };
        match resolution {
            Resolution::Hit { .. } => Ok(0),
            Resolution::Miss { slot, evicted } => {
                let slot_bytes = self.slot_bytes;
                self.fill_or_roll_back(id, evicted, || {
                    if ring_off + slot_bytes > ring.len_bytes() {
                        return Err(be(format!(
                            "pager ring overrun: slot at {ring_off} + {slot_bytes} > {} bytes",
                            ring.len_bytes()
                        )));
                    }
                    let base = as_vk_buf(ring)?
                        .mapped_ptr()
                        .ok_or_else(|| be("pager staging ring is not persistently mapped"))?;
                    // SAFETY: `[ring_off, ring_off + slot_bytes)` lies inside the ring (checked
                    // above) and is this caller's own region of the persistently-mapped ring —
                    // reserved by the cursor before this call and not reused until the recording
                    // that reads it completes (the fn's ring contract). No other thread holds a
                    // reference to it.
                    let dst =
                        unsafe { std::slice::from_raw_parts_mut(base.add(ring_off), slot_bytes) };
                    fill(dst)
                })?;
                self.record_staged_placement(rec, id, slot, evicted);
                rec.copy(
                    ring,
                    ring_off,
                    self.arena.as_ref(),
                    slot as usize * self.slot_bytes,
                    self.slot_bytes,
                );
                Ok(self.slot_bytes)
            }
        }
    }

    /// Admit `id`, which nothing has asked for yet, into a FREE slot: the copy of its bytes from
    /// `src[src_off..]` (already written there) into the slot is recorded through `rec`, under the
    /// placement bookkeeping [`Self::touch_staged`] keeps — so [`Self::forget_unsubmitted`] takes
    /// it back if `rec` is discarded. It inserts at the cold end, like a prefill sweep's admission,
    /// and never evicts: with no free slot the call is refused and nothing changes, so no caller
    /// can make a fill displace a block. A resident `id` is left alone (`false`). Counted among the
    /// pager's misses, and in [`Self::fills`].
    pub fn fill_staged(
        &mut self,
        rec: &crate::recorder::Recorder<'_>,
        src: &dyn Buffer,
        src_off: usize,
        id: BlockId,
    ) -> Result<bool> {
        if self.is_resident(id) {
            return Ok(false);
        }
        if self.pager.resident_count() >= self.pager.n_slots() {
            return Err(be(format!(
                "pager: fill of block {id} refused — every slot is taken, and a fill never evicts"
            )));
        }
        if src_off + self.slot_bytes > src.len_bytes() {
            return Err(be(format!(
                "pager: fill of block {id} reads past its {}-byte source",
                src.len_bytes()
            )));
        }
        // A free slot exists, and the pager hands out free slots before it evicts anything.
        let Resolution::Miss { slot, evicted } = self.pager.touch_cold(id) else {
            return Err(be(format!(
                "pager: fill of block {id}, checked absent, resolved as a hit"
            )));
        };
        debug_assert!(evicted.is_none(), "a free slot cannot have evicted");
        self.record_staged_placement(rec, id, slot, evicted);
        rec.copy(
            src,
            src_off,
            self.arena.as_ref(),
            slot as usize * self.slot_bytes,
            self.slot_bytes,
        );
        self.fills += 1;
        Ok(true)
    }

    /// `n` host-mirror LUT words starting at block id `base` — the source a frozen tape window
    /// copies from (see [`MoePagerSession::lut_window`]).
    fn lut_words(&self, base: usize, n: usize) -> &[u32] {
        &self.lut_host[base..base + n]
    }

    /// Mirror one miss's placement into the host LUT and mark it dirty — the shared
    /// eviction-then-insert bookkeeping formerly triplicated across [`Self::touch_staged`],
    /// [`Self::schedule_staged`] and [`Self::ensure_resident`]. Byte-for-byte the same writes those
    /// inline blocks made (see [`apply_placement`]); the one place a wrong LUT entry becomes
    /// silent-zero MoE output, so it lives in exactly one function now.
    fn record_placement(&mut self, id: BlockId, slot: u32, evicted: Option<u32>) {
        apply_placement(&mut self.lut_host, id, slot, evicted);
        self.lut_dirty = true;
        self.placements += 1;
    }

    /// Produce a miss's bytes with `fill`, or take the miss back if that fails.
    ///
    /// The pager has already placed `id` in a slot (displacing `evicted` when the arena was full)
    /// by the time the bytes are produced, and the bytes can fail — a disk read, an exhausted host
    /// tier, a ring overrun. Left as it is, that is a block "resident" in a slot holding somebody
    /// else's bytes: a later touch hits it and the dispatch reads them as its weights. So on an
    /// error `id` is evicted again (its slot goes back to the free list) and its LUT entry stays
    /// absent. The displaced block stays displaced — its bytes are still in the slot, but the
    /// pager no longer holds it — so its entry is cleared too; afterwards no entry names the slot.
    /// Nothing reaches [`Self::record_staged_placement`] until `fill` succeeded, so the rolled-back
    /// miss is on no recording's list either.
    ///
    /// The counters are not unwound: a failed fill still counts the miss it was, and the
    /// eviction when it displaced a block, because both happened to the cache. `hits + misses` is
    /// still the number of touches, and the next touch of `id` is another miss.
    fn fill_or_roll_back<T>(
        &mut self,
        id: BlockId,
        evicted: Option<u32>,
        fill: impl FnOnce() -> Result<T>,
    ) -> Result<T> {
        let filled = fill();
        if filled.is_err() {
            self.roll_back(id, evicted);
        }
        filled
    }

    /// Take back a miss whose bytes could not be produced (see [`Self::fill_or_roll_back`]).
    fn roll_back(&mut self, id: BlockId, evicted: Option<u32>) {
        self.pager.evict(id);
        apply_placement(&mut self.lut_host, id, NOT_RESIDENT, evicted);
        self.lut_dirty = true;
        self.placements += 1;
    }

    /// Whether the arena is host-mapped, so [`Self::touch_direct`] can write its slots.
    pub fn is_host_mapped(&self) -> bool {
        self.arena_ptr().is_some()
    }

    fn arena_ptr(&self) -> Option<*mut u8> {
        as_vk_buf(self.arena.as_ref()).ok()?.mapped_ptr()
    }

    /// Resolve `ids` in order against a host-mapped arena, writing each miss's bytes straight into
    /// its slot — no staging ring, no recorded copy. A miss whose bytes `ready` already holds (the
    /// read-ahead's) is copied from them; the rest are read by `read` in parallel, each into its own
    /// slot. A miss whose read fails is taken back, as [`Self::fill_or_roll_back`] does, and the
    /// first error is returned once every read has finished.
    ///
    /// Contract: no GPU work still in flight may read a slot this call can evict. The routed decode
    /// path meets it: its router readback waited for everything submitted before, and the blocks
    /// touched earlier in the same batch (the overlapped hits, the only work submitted since) are
    /// protected from eviction for the batch. Host writes to the (coherent) mapping are visible to
    /// every later submission.
    pub fn touch_direct(
        &mut self,
        ids: &[BlockId],
        scan: bool,
        mut ready: impl FnMut(BlockId) -> Option<Vec<u8>>,
        read: impl Fn(BlockId, &mut [u8]) -> Result<()> + Sync,
    ) -> Result<()> {
        use rayon::prelude::*;
        let base = self
            .arena_ptr()
            .ok_or_else(|| be("pager: direct staging needs a host-mapped arena"))?
            as usize;
        let slot_bytes = self.slot_bytes;
        // SAFETY: every slot index the pager hands out is < n_slots, so the region lies inside the
        // mapped arena; each miss owns a distinct slot, so no two writers alias.
        let slot_mem = |slot: u32| unsafe {
            std::slice::from_raw_parts_mut((base + slot as usize * slot_bytes) as *mut u8, slot_bytes)
        };
        let mut to_read: Vec<(BlockId, u32, Option<u32>)> = Vec::new();
        for &id in ids {
            let resolution = if scan { self.pager.touch_cold(id) } else { self.pager.touch(id) };
            let Resolution::Miss { slot, evicted } = resolution else {
                continue;
            };
            match ready(id) {
                Some(bytes) if bytes.len() <= slot_bytes => {
                    slot_mem(slot)[..bytes.len()].copy_from_slice(&bytes);
                    self.record_placement(id, slot, evicted);
                }
                _ => to_read.push((id, slot, evicted)),
            }
        }
        let results: Vec<Result<()>> =
            to_read.par_iter().map(|&(id, slot, _)| read(id, slot_mem(slot))).collect();
        let mut first_err = None;
        for ((id, slot, evicted), result) in to_read.into_iter().zip(results) {
            match result {
                Ok(()) => self.record_placement(id, slot, evicted),
                Err(e) => {
                    self.roll_back(id, evicted);
                    first_err.get_or_insert(e);
                }
            }
        }
        first_err.map_or(Ok(()), Err)
    }

    /// [`Self::record_placement`] for a miss whose copy goes into `rec` rather than an immediate
    /// submit, noted so [`Self::forget_unsubmitted`] can undo it if that recording is discarded.
    /// Called only once the miss's bytes are in the ring (see [`Self::fill_or_roll_back`]).
    fn record_staged_placement(
        &mut self,
        rec: &crate::recorder::Recorder<'_>,
        id: BlockId,
        slot: u32,
        evicted: Option<u32>,
    ) {
        self.record_placement(id, slot, evicted);
        // Recording is sequential and a recording is only replaced by submitting or discarding
        // it, so a miss for a newer one means the older one's copies were submitted.
        if self.staged_serial != Some(rec.serial()) {
            self.staged.clear();
            self.staged_serial = Some(rec.serial());
        }
        self.staged.push(id);
    }

    /// The recording `serial` is being discarded: its ring→arena copies will never run, so every
    /// block it placed goes back to absent (pager and LUT mirror) instead of being served from a
    /// slot that still holds its previous occupant. A block a later miss in the same recording
    /// already displaced is gone from the pager and is skipped.
    pub fn forget_unsubmitted(&mut self, serial: u64) {
        if self.staged_serial != Some(serial) {
            return;
        }
        for id in self.staged.drain(..) {
            if self.pager.evict(id).is_some() {
                apply_placement(&mut self.lut_host, id, NOT_RESIDENT, None);
                self.lut_dirty = true;
                self.placements += 1;
            }
        }
        self.staged_serial = None;
    }

    /// [`Self::touch_staged`]'s DENSE-STREAMING twin: residency via the exact cyclic-sweep policy
    /// (`infr_core::pager::Pager::schedule` — dense layer order is deterministic, so every miss
    /// is known in advance and no LUT/readback machinery is involved) and the block's bytes given
    /// as SEGMENTS (a fused qkv/gate_up block keeps its component tensors' zero-copy mmap slices;
    /// materializing the concat would double the streamed model's host RAM). Returns
    /// `(slot, ring_bytes_consumed)` — 0 consumed on a hit; a miss memcpys the segments
    /// back-to-back into the ring at `ring_off` and records the ring→arena slot copy, exactly
    /// like `touch_staged` (same ring-region-lifetime contract). The segments' total may be up to
    /// `slot_bytes - 3` short of the slot (the stride is padded to the pool's block/word
    /// alignment); the pad tail is never read by a dispatch (every kernel read stays within the
    /// block's `numel`). The caller must have verified the current ring half fits `slot_bytes`
    /// BEFORE calling (a miss here always consumes a full slot stride of ring accounting).
    ///
    /// The host LUT mirror is kept coherent (eviction/insert) so a pager can't be silently
    /// half-adopted by a LUT-reading path later, but dense dispatch never reads it — the slot
    /// index returned here is baked into the dispatch's weight element offset instead.
    ///
    /// `host` is the pool's tier below, required exactly when `bytes` is [`DenseBytes::Host`]. That
    /// is the case that makes this three-tiered: a VRAM miss resolves against DRAM, which either
    /// hits (a memcpy out of its arena) or reads the model file into it first.
    pub fn schedule_staged(
        &mut self,
        rec: &crate::recorder::Recorder<'_>,
        ring: &dyn Buffer,
        ring_off: usize,
        id: BlockId,
        bytes: &DenseBytes,
        host: Option<&HostPager>,
    ) -> Result<(u32, usize)> {
        match self.pager.schedule(id) {
            Resolution::Hit { slot } => Ok((slot, 0)),
            Resolution::Miss { slot, evicted } => {
                let slot_bytes = self.slot_bytes;
                let fits = |total: usize| {
                    debug_assert!(
                        total <= slot_bytes,
                        "dense block bytes ({total}) exceed the pool's slot stride ({slot_bytes})"
                    );
                };
                // All-or-nothing, as in `touch_staged`: a block whose bytes cannot be produced is
                // taken back out rather than left resident over its slot's previous occupant.
                let total = self.fill_or_roll_back(id, evicted, || {
                    let base = as_vk_buf(ring)?
                        .mapped_ptr()
                        .ok_or_else(|| be("pager staging ring is not persistently mapped"))?;
                    Ok(match bytes {
                        DenseBytes::Mmap(segments) => {
                            let total: usize = segments.iter().map(|s| expert_bytes(s).len()).sum();
                            fits(total);
                            let mut off = ring_off;
                            for s in segments {
                                let seg = expert_bytes(s);
                                par_copy_to_mapped(seg, unsafe { base.add(off) });
                                off += seg.len();
                            }
                            total
                        }
                        DenseBytes::Host => {
                            let host = host.ok_or_else(|| {
                                be(format!(
                                    "dense pager: block {id} has no host tier to read from"
                                ))
                            })?;
                            let n = host.block_bytes(id).ok_or_else(|| {
                                be(format!(
                                    "dense pager: block {id} is unknown to the host tier"
                                ))
                            })?;
                            fits(n);
                            // Delivered STRAIGHT into the ring. `HostPager::fill` copies out of
                            // its arena on a hit and reads into a free slot while one remains, but
                            // once the arena is full it reads the block into this buffer directly
                            // — one copy on the streaming majority instead of two, which is the
                            // cost `docs/perf/results.md` measured the pin-then-memcpy shape
                            // paying.
                            //
                            // SAFETY: `[ring_off, ring_off + n)` is this caller's own region of
                            // the persistently-mapped ring — reserved by the cursor before this
                            // call, and not reused until the recording that reads it completes
                            // (the fn's ring contract). No other thread can hold a reference to
                            // it.
                            let dst =
                                unsafe { std::slice::from_raw_parts_mut(base.add(ring_off), n) };
                            host.fill(id, dst)?;
                            n
                        }
                    })
                })?;
                self.record_staged_placement(rec, id, slot, evicted);
                // Word-align the copy length (the ring pad bytes it may carry are never read —
                // see the fn doc); `total <= slot_bytes` and `slot_bytes % 4 == 0` keep it in
                // the slot.
                rec.copy(
                    ring,
                    ring_off,
                    self.arena.as_ref(),
                    slot as usize * self.slot_bytes,
                    total.next_multiple_of(4),
                );
                Ok((slot, self.slot_bytes))
            }
        }
    }

    /// Open a touch batch — see `infr_core::pager::Pager::begin_batch`. One batch = one
    /// (layer, role) residency resolution; blocks it touches are eviction-protected until the
    /// next batch opens.
    pub fn begin_batch(&mut self) {
        self.pager.begin_batch();
    }

    /// Ensure `id` is resident, uploading `bytes` (exactly `slot_bytes`) through `staging` if it's
    /// a miss, with one synchronous submit per miss. No production path calls this — the
    /// execution path stages through [`Self::touch_staged`]; it is the paged-kernel parity tests'
    /// way to fill an arena and the device LUT without a recorder. Updates the HOST lut mirror
    /// immediately; the device copy is deferred to
    /// [`flush_lut`](Self::flush_lut) so a caller resolving several ids for one batch (see
    /// `infr_core::pager`'s within-batch note, which applies here unchanged) pays for exactly one
    /// LUT upload per batch, not one per id.
    pub fn ensure_resident(
        &mut self,
        vk: &VulkanBackend,
        staging: &dyn Buffer,
        id: BlockId,
        bytes: &[u8],
    ) -> Result<u32> {
        debug_assert_eq!(
            bytes.len(),
            self.slot_bytes,
            "block byte size must match the arena's slot size"
        );
        match self.pager.touch(id) {
            Resolution::Hit { slot } => Ok(slot),
            Resolution::Miss { slot, evicted } => {
                vk.upload(staging, bytes)?;
                copy_into_slot(vk, staging, self.arena.as_ref(), slot, self.slot_bytes)?;
                self.record_placement(id, slot, evicted);
                Ok(slot)
            }
        }
    }

    /// Push the host LUT mirror to the device if anything changed since the last flush. Callers
    /// resolving a whole batch of ids must call this exactly once, AFTER every `ensure_resident`
    /// for that batch and BEFORE recording any dispatch that reads the LUT — the within-batch
    /// eviction-safety argument on `infr_core::pager::Pager` only holds if the LUT a dispatch
    /// reads reflects EVERY id that batch touched, not a partial prefix.
    pub fn flush_lut(&mut self, vk: &VulkanBackend) -> Result<()> {
        if self.lut_dirty {
            vk.upload(self.lut_dev.as_ref(), bytemuck::cast_slice(&self.lut_host))?;
            self.lut_dirty = false;
        }
        Ok(())
    }
}

/// Parallel memcpy of one expert's bytes into the mapped staging ring. The single-thread copy is
/// the staging bottleneck (the bandwidth probe's 22 GB/s is a hot-source best case; streaming
/// distinct experts out of a 37 GB page-cache-backed mmap into write-combined ReBAR runs well
/// below that) — chunked `copy_nonoverlapping` across the rayon pool recovers most of the
/// PCIe/DRAM headroom. 4 MiB chunks: big enough for streaming stores, small enough to spread a
/// 14-18 MB expert across several workers.
fn par_copy_to_mapped(src: &[u8], dst: *mut u8) {
    use rayon::prelude::*;
    const CHUNK: usize = 4 << 20;
    if src.len() <= CHUNK {
        unsafe { std::ptr::copy_nonoverlapping(src.as_ptr(), dst, src.len()) };
        return;
    }
    let dst_addr = dst as usize; // Send-able; each chunk writes a disjoint range
    src.par_chunks(CHUNK).enumerate().for_each(|(i, c)| unsafe {
        std::ptr::copy_nonoverlapping(c.as_ptr(), (dst_addr + i * CHUNK) as *mut u8, c.len());
    });
}

/// Copy one block's bytes into the front of its ring region — the miss half of
/// [`GpuPager::touch_staged`] for a source already in host memory (a mmap'd bank, a pinned host
/// slot). Errors rather than overrunning the region if the block is larger than the slot.
fn copy_block(src: &[u8], dst: &mut [u8]) -> Result<()> {
    let room = dst.len();
    let dst = dst.get_mut(..src.len()).ok_or_else(|| {
        be(format!(
            "pager: a {}-byte block does not fit its {room}-byte ring region",
            src.len()
        ))
    })?;
    par_copy_to_mapped(src, dst.as_mut_ptr());
    Ok(())
}

/// Device-to-device copy of `len` bytes from `src[0..len]` into `dst[slot*len .. (slot+1)*len]` —
/// the pager's slot placement, which the shared `Backend::copy_buffer` can't express (it always
/// copies `[0, bytes)` on both sides). Internal to this crate: raw `ash` calls mirroring
/// `VulkanBackend::upload`'s device-copy branch exactly, just with a nonzero destination offset.
fn copy_into_slot(
    vk: &VulkanBackend,
    src: &dyn Buffer,
    dst: &dyn Buffer,
    slot: u32,
    len: usize,
) -> Result<()> {
    let (s, d) = (as_vk_buf(src)?, as_vk_buf(dst)?);
    let (sb, db) = (s.buffer, d.buffer);
    let dst_offset = slot as u64 * len as u64;
    let shared = Arc::clone(&vk.shared);
    vk.one_shot(move |cmd| unsafe {
        let region = vk::BufferCopy {
            src_offset: 0,
            dst_offset,
            size: len as u64,
        };
        shared.device.cmd_copy_buffer(cmd, sb, db, &[region]);
    })
}

// ─── MoE expert-bank paging session (slice 2: wiring into the execution path) ─────────────────
//
// The pieces above are the block-agnostic host<->VRAM cache; everything below is the MoE-specific
// glue: one [`GpuPager`] POOL per (expert role, per-expert byte size) pair, a table mapping a
// bound weight BUFFER's identity to where its layer's expert bytes live (the mmap'd GGUF or the
// pool's host tier), and the one persistent staging ring every pool's uploads share.
//
// Why (role, slot_bytes) pools and not one pager per role: the arena/LUT design requires every
// block sharing an arena to have the SAME byte size (fixed slot offsets + a word-base LUT), and
// the GEMV/GEMM kernels additionally assume the layer's dtype when decoding a slot's bytes. Two
// shapes break a naive per-role pager:
//   - MIXED-dtype roles: unsloth-dynamic (UD) quants bump a SUBSET of layers' banks to a wider
//     format for quality (gemma-4-MoE: down = Q5_1 on 29 layers + Q8_0 on 1; DiffusionGemma:
//     down = Q5_0/Q8_0 16/14; Qwen3.6-UD: down mixes Q4_K/Q6_K). Slot sizes differ per dtype, so
//     one arena can't hold both — but a pool PER byte-size can: each layer registers into the
//     pool matching its own per-expert byte size, and a dispatch only ever reads ids of ONE
//     layer (whose dtype it knows statically from the graph), so blocks of different dtypes that
//     happen to share a byte size may even share a pool safely.
//   - FUSED gate_up banks (gemma-4 MoE / DiffusionGemma `ffn_gate_up_exps`): a fused expert is
//     just a BIGGER uniform block ([ne, 2*n_ff_exp] instead of [ne, n_ff_exp]) — it pages under
//     `Role::Gate` with its own slot size, and the model simply has no `Role::Up` pool.
// Every pool shares the same GLOBAL block-id space (`layer_index * n_expert + local_id`), so the
// paged kernels' `lut[layer_base + expert]` hop is unchanged — a pool's LUT just holds
// NOT_RESIDENT for the layers that live in other pools (they are never asked for).
//
// Design note (see the task doc): `Op::MoeFfn` carries NO `paged` flag. A paged layer's graph is
// byte-for-byte the same shape as a resident one (same tensor roles, same op) — only the ACTUAL
// buffer bound at `gate_exps`/`up_exps`/`down_exps` differs (a tiny placeholder vs the full
// upload). Threading a per-layer paging flag through `generate_dense_backend` (~20 parameters, 16
// call sites shared by CPU/Vulkan/Metal) to recompute at every graph-build call is a much bigger,
// riskier diff than keying off the buffer ACTUALLY bound at execute time — which the adapter
// already has in hand via `Bindings`. So the placement decision lives entirely on this side: the
// seam registers each paged layer's source bytes once at weight-load time, keyed by the stable
// identity of the (tiny, otherwise-unread) placeholder buffer it bound in place of a real upload;
// `execute_static` looks up that identity when it meets a `MoeFfn` op, and only diverts to the
// segmented paged path on a hit. CPU and Metal never call any of this — zero changes there.
use std::sync::Mutex;

/// One paged expert role. A FUSED gate_up bank registers under `Gate` (see the module-section doc
/// above); a fused model simply has no `Up` sources. Roles with mixed per-expert byte sizes
/// across layers span several pools — the (role, slot_bytes) pair, not the role alone, names a
/// pool.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Role {
    Gate,
    Up,
    Down,
}

impl Role {
    fn name(self) -> &'static str {
        match self {
            Role::Gate => "gate",
            Role::Up => "up",
            Role::Down => "down",
        }
    }
}

/// Stable identity of a bound `&dyn Buffer` — a thin-pointer cast of the trait object's data
/// pointer, which Box/heap allocation guarantees stable for the buffer's whole lifetime (the
/// model's `SeamWeights::wbufs` never reallocates the Boxes themselves once loaded, only the Vec
/// that briefly held them during construction). Used to recognize "the SAME placeholder buffer
/// bound at this TensorId, across however many differently-shaped Graphs reuse it" without
/// depending on `TensorId` staying numerically stable across graphs (it doesn't — see the module
/// doc's design note).
pub fn buffer_identity(b: &dyn Buffer) -> usize {
    std::ptr::from_ref(b) as *const () as usize
}

/// One expert/segment source's bytes. `Arc<T>` itself implements `AsRef<T>`, so a bare
/// `arc.as_ref()` would resolve to THAT (returning the fat `&(dyn AsRef<[u8]> + Send + Sync)`)
/// instead of the inner `AsRef<[u8]>::as_ref` every caller needs — force the deref-to-trait-object
/// FIRST so only the trait object's own impl is a candidate. Factored so every call site shares
/// this one guarded deref (a copy that omits it compiles but resolves wrong).
fn expert_bytes(arc: &Arc<dyn AsRef<[u8]> + Send + Sync>) -> &[u8] {
    let inner: &(dyn AsRef<[u8]> + Send + Sync) = &**arc;
    inner.as_ref()
}

/// Flush every pool's trace and its host tier's — all of them, even after one fails — and return
/// the first failure, but only the first time this session sees one (`reported`): a failed trace
/// stays failed, and the stats points that flush run after every generation.
fn flush_traces<'a>(
    pools: impl Iterator<Item = (&'a mut GpuPager, Option<&'a Arc<HostPager>>)>,
    reported: &mut bool,
) -> Result<()> {
    let mut first = None;
    for (pager, host) in pools {
        let results = [
            pager.flush_trace(),
            host.map_or(Ok(()), |h| h.flush_trace()),
        ];
        for r in results {
            if let (Err(e), None) = (r, &first) {
                first = Some(e);
            }
        }
    }
    match first {
        Some(e) if !*reported => {
            *reported = true;
            Err(e)
        }
        _ => Ok(()),
    }
}

/// The shared `hits/misses/evictions/hit_rate` fragment of both sessions' `paging.stats` lines
/// (each session prepends its own label + slot size and appends its own slot-count suffix).
fn stats_suffix(s: &PagerStats) -> String {
    format!(
        "hits={} misses={} evictions={} hit_rate={:.3}",
        s.hits,
        s.misses,
        s.evictions,
        s.hit_rate(),
    )
}

/// Which tier one paged layer's per-role expert bank is read from.
///
/// Either way, "expert `e` is the `e`-th equal-size contiguous slice" holds for every GGUF MoE bank
/// in this codebase (`Op::MoeFfn`'s doc), so `stride_bytes` locates any expert with no
/// quant-format-specific math — the two arms differ only in whether that slice is reached through
/// the mapping or read from the file.
pub enum ExpertBytes {
    /// One zero-copy view of the whole per-layer bank; expert `e` is the `e`-th equal-size slice.
    Mmap(Arc<dyn AsRef<[u8]> + Send + Sync>),
    /// The pool's host DRAM tier ([`MoePoolSpec::host`]), which holds ONE BLOCK PER EXPERT under
    /// the same global id the arena uses (`layer_base + local_id`). The bank is never viewed whole
    /// on this path — an expert is read from the model file on its own, which is what lets a model
    /// far larger than host RAM route through a bounded arena.
    Host,
}

/// Where one paged layer's per-role expert bank lives ([`ExpertBytes`]), plus the byte stride of
/// ONE expert within it. The mmap arm keeps the bank alive via `Arc` — see `infr_gguf::TensorBytes`,
/// which that trait object mirrors without infr-vulkan taking a dependency on infr-gguf.
pub struct ExpertSource {
    pub bytes: ExpertBytes,
    pub stride_bytes: usize,
    /// This layer's offset into the role's shared LUT/arena block-id space
    /// (`layer_index * n_expert`) — turns a per-layer LOCAL expert id (what the router/top-k
    /// produces, `0..n_expert`) into a GLOBAL `BlockId` unique across every paged layer of this
    /// role, so one `Pager`/LUT can hold experts from many layers at once.
    pub layer_base: u32,
}

/// One arena pool: every block in it shares `slot_bytes` (see the section doc above for why the
/// pool key is `(role, slot_bytes)`, not the role alone).
struct Pool {
    role: Role,
    slot_bytes: usize,
    pager: GpuPager,
    /// This pool's tier BELOW VRAM, holding one block per expert (see [`ExpertBytes::Host`]), or
    /// `None` to read every miss from the mmap.
    host: Option<Arc<HostPager>>,
    /// Blocks registered into this pool: the experts of every layer [`MoePagerSession::register`]
    /// placed here.
    registered: usize,
    /// The global block ids (`layer_base` of the layers) this pool takes. Every id by default;
    /// narrowed by [`MoePagerSession::restrict_pool`] when one role's slots are split over several
    /// pools so that no single arena grows past what the driver can address.
    blocks: std::ops::Range<u32>,
}

impl Pool {
    /// Whether the arena has a slot for every block registered into it, so that nothing it ever
    /// admits displaces another block — the condition under which a fill is free of eviction, now
    /// and later (see [`MoePagerSession::request_fills`]).
    fn holds_every_block(&self) -> bool {
        self.registered <= self.pager.n_slots()
    }
}

/// One model's whole paged-MoE session: the `(role, slot_bytes)` arena pools + the shared
/// persistent staging ring their uploads reuse (the bandwidth probe's headline finding — see
/// `pager.rs`'s module doc and `tests/bandwidth_probe.rs`). Lives on the `VulkanBackend` HANDLE
/// (NOT `VulkanShared` — the session's buffers hold `Arc<VulkanShared>` clones, and parking it on
/// the shared state made an Arc cycle that leaked the device's whole VRAM footprint until process
/// exit; see the `moe_pager` field doc in lib.rs) for as long as the backend that loaded the
/// paged model lives (`VulkanBackend::init_moe_pager`); `None` for every non-paged model — zero
/// cost, zero behavior change on the common (fits-in-VRAM) path.
pub struct MoePagerSession {
    pools: Vec<Pool>,
    /// `buffer_identity(placeholder)` -> (role, pool index, this layer's expert source, its expert
    /// count — what `stage_role` checks a routed id against), for every PAGED `_exps` tensor. A
    /// non-paged layer's gate/up/down buffer is never registered here — the adapter's lookup
    /// simply misses and falls through to the ordinary resident-weight path.
    sources: HashMap<usize, (Role, usize, ExpertSource, u32)>,
    /// Banks that live INSIDE another registered bank's slots (an expert pack's blob holds a
    /// layer's gate_up AND down slices of one expert): `buf_id` -> (its role, the registered
    /// bank's `buf_id`, the byte offset of this bank's slice within that bank's slot). Such a bank
    /// is never staged on its own: it is resident exactly when its host bank is, and its kernels
    /// read `arena_addr + slot * slot_bytes + offset`.
    aliases: HashMap<usize, (Role, usize, usize)>,
    /// Pinned staging RING for the recorded-upload path ([`GpuPager::touch_staged`]): two
    /// fence-rotated halves of [`Self::ring_half_bytes`] each, so the CPU stages the next
    /// segment's misses while the GPU executes the previous one (see
    /// `adapter::execute_paged_moe`'s rotation). Sized by [`MoePagerLayout::ring_bytes`].
    ring: Box<dyn Buffer>,
    ring_half_bytes: usize,
    /// LUT tape: an append-only run of frozen per-(layer, role) LUT windows (`n_expert` u32 slot
    /// indices each, written by [`Self::lut_window`]). Dispatches read `tape[window + local_id]`
    /// instead of the live pool LUT, so host-side staging for LATER layers can keep mutating the
    /// mirror while EARLIER layers' recorded-but-in-flight dispatches still read a consistent
    /// view — the in-flight-LUT rule that a single mutable device LUT cannot satisfy once
    /// several layers record into one submission. The cursor is the adapter's (reset only after
    /// a full drain).
    tape: Box<dyn Buffer>,
    tape_words: usize,
    print_stats: bool,
    /// Whether a `paging.trace` write failure was already reported (see [`flush_traces`]).
    trace_failure_reported: bool,
    /// Filling experts no token routed to ([`Self::request_fills`]).
    fills: Fills,
    /// Read-ahead of expert bytes for a stream-only tier's misses ([`Self::prefetch_routed`]), or
    /// `None` when it is turned off (`INFR_PREFETCH_MB=0`).
    prefetch: Option<Prefetch>,
    /// Whether every Q4_0 expert matrix in the slots is split (its quants, then its scales) —
    /// set from a split expert pack ([`Self::set_experts_split`]); the paged kernels read it.
    experts_split: bool,
}

/// The background fill reader's staging buffer, in bytes: as many experts read and not yet
/// copied into the arena as fit in it, and never fewer than one. It bounds the memory filling
/// uses and how far the reader runs ahead of the forwards that admit what it read.
pub const FILL_AHEAD_BYTES: usize = 64 << 20;

/// How many experts of `slot_bytes` the fill staging buffer holds: as many as fit in
/// [`FILL_AHEAD_BYTES`], and never fewer than one, so that an expert larger than that is still
/// filled rather than never requested.
fn fill_slot_count(slot_bytes: usize) -> usize {
    (FILL_AHEAD_BYTES / slot_bytes.max(1)).max(1)
}

/// Where the background reader takes one fill's bytes from (see [`ExpertBytes`]).
enum FillFrom {
    /// The layer's whole bank in memory or mapped; the expert starts at `offset`.
    Bank {
        bank: Arc<dyn AsRef<[u8]> + Send + Sync>,
        offset: usize,
    },
    /// The pool's tier below, read through [`HostPager::read`].
    Host(Arc<HostPager>),
}

/// One expert the reader is asked for: block `id` (of the layer whose experts start at block
/// `layer`) in pool `pool`, `len` bytes.
struct FillJob {
    pool: usize,
    layer: u32,
    id: BlockId,
    len: usize,
    from: FillFrom,
}

/// One expert the reader has read into staging slot `slot`, or failed to.
struct FillReady {
    pool: usize,
    layer: u32,
    id: BlockId,
    slot: usize,
    read: Result<()>,
}

/// The queue between [`MoePagerSession`] and its reader thread.
#[derive(Default)]
struct FillQueue {
    jobs: std::collections::VecDeque<FillJob>,
    ready: Vec<FillReady>,
    /// Staging slots that hold nothing anyone needs: neither a read in progress, nor a ready
    /// expert, nor bytes a recorded copy has yet to read.
    free: Vec<usize>,
    stop: bool,
    /// The reader last went to sleep with jobs queued and no free slot — waiting for a release.
    /// Lets a unit test see that it waits for a held slot instead of guessing with a sleep.
    #[cfg(test)]
    starved: bool,
}

struct FillShared {
    queue: Mutex<FillQueue>,
    /// Signalled when a job is queued, a slot is freed, or the reader is told to stop.
    wake: std::sync::Condvar,
}

/// The mapped memory [`FillReader`] reads experts into.
enum FillMemory {
    /// A host-visible buffer the arena copies read from ([`FillReader::buffer`]).
    Gpu(Box<dyn Buffer>),
    /// Plain host memory, for the reader's unit tests, which have no device.
    #[cfg(test)]
    Host(Vec<std::cell::UnsafeCell<u8>>),
}

impl FillMemory {
    /// The first byte, and the whole extent in bytes.
    fn extent(&self) -> Result<(*mut u8, usize)> {
        match self {
            FillMemory::Gpu(b) => {
                let p = as_vk_buf(b.as_ref())?
                    .mapped_ptr()
                    .ok_or_else(|| be("moe pager: fill staging buffer is not mapped"))?;
                Ok((p, b.len_bytes()))
            }
            #[cfg(test)]
            FillMemory::Host(v) => Ok((std::cell::UnsafeCell::raw_get(v.as_ptr()), v.len())),
        }
    }
}

/// The fill staging memory's first byte, handed to the reader thread.
struct SlotBase(*mut u8);

// SAFETY: only the reader thread dereferences it, and only for a slot it holds exclusively (see
// `FillReader::run`); the memory it points into is owned by the `FillReader`, which joins that
// thread before freeing it.
unsafe impl Send for SlotBase {}

/// The background thread that reads fills' bytes straight into a mapped staging buffer, so that a
/// forward neither reads nor copies them: it records one buffer-to-arena copy per expert. The
/// reader holds the sources it reads from (bank `Arc`s, the tier below), never the session or the
/// device; it owns the staging memory, and its `Drop` stops and joins the thread before that
/// memory is freed.
///
/// Every call from the session side answers `None` (or `false`) once the thread has ended or
/// poisoned the queue's lock: the caller then turns fills off, and nothing waits on a dead reader.
struct FillReader {
    shared: Arc<FillShared>,
    thread: Option<std::thread::JoinHandle<()>>,
    /// Freed after the thread is joined: `Drop` below runs before the fields drop.
    memory: FillMemory,
    slot_bytes: usize,
    n_slots: usize,
}

impl FillReader {
    /// Start a reader over `memory`, which must hold `n_slots` slots of `slot_bytes`.
    fn spawn(memory: FillMemory, slot_bytes: usize, n_slots: usize) -> Result<Self> {
        let (base, len) = memory.extent()?;
        if n_slots == 0 || slot_bytes.checked_mul(n_slots).is_none_or(|n| n > len) {
            return Err(be(format!(
                "moe pager: a {len}-byte fill staging buffer cannot hold {n_slots} x {slot_bytes} B"
            )));
        }
        let shared = Arc::new(FillShared {
            queue: Mutex::new(FillQueue {
                free: (0..n_slots).collect(),
                ..FillQueue::default()
            }),
            wake: std::sync::Condvar::new(),
        });
        let worker = Arc::clone(&shared);
        let base = SlotBase(base);
        let thread = std::thread::Builder::new()
            .name("infr-moe-fill".into())
            .spawn(move || Self::run(&worker, base, slot_bytes))
            .map_err(|e| be(format!("moe pager: fill reader thread not started: {e}")))?;
        Ok(Self {
            shared,
            thread: Some(thread),
            memory,
            slot_bytes,
            n_slots,
        })
    }

    fn run(shared: &FillShared, base: SlotBase, slot_bytes: usize) {
        loop {
            let (job, slot) = {
                let Ok(mut q) = shared.queue.lock() else {
                    return;
                };
                loop {
                    if q.stop {
                        return;
                    }
                    if !q.jobs.is_empty() && !q.free.is_empty() {
                        let job = q.jobs.pop_front().expect("checked non-empty");
                        break (job, q.free.pop().expect("checked non-empty"));
                    }
                    #[cfg(test)]
                    {
                        q.starved = !q.jobs.is_empty();
                    }
                    q = match shared.wake.wait(q) {
                        Ok(q) => q,
                        Err(_) => return,
                    };
                    #[cfg(test)]
                    {
                        q.starved = false;
                    }
                }
            };
            let read = if job.len > slot_bytes {
                Err(be(format!(
                    "moe pager: a {}-byte expert does not fit a {slot_bytes}-byte fill slot",
                    job.len
                )))
            } else {
                // SAFETY: `slot` came off the free list under the lock, so this thread is its only
                // holder: the session returns a slot to the list only once no recorded copy will
                // read it again, and this thread hands it on (in `ready`) only after this write
                // ends. The slot lies inside the memory `spawn` checked, which outlives this
                // thread: the owning `FillReader` joins it before freeing the memory.
                let dst = unsafe {
                    std::slice::from_raw_parts_mut(base.0.add(slot * slot_bytes), job.len)
                };
                match &job.from {
                    FillFrom::Bank { bank, offset } => expert_bytes(bank)
                        .get(*offset..*offset + job.len)
                        .map(|src| dst.copy_from_slice(src))
                        .ok_or_else(|| be("moe pager: fill past the end of its layer's bank")),
                    FillFrom::Host(host) => host.read(job.id, dst).map(|_| ()),
                }
            };
            let Ok(mut q) = shared.queue.lock() else {
                return;
            };
            q.ready.push(FillReady {
                pool: job.pool,
                layer: job.layer,
                id: job.id,
                slot,
                read,
            });
        }
    }

    /// The queue, unless the reader has ended (a panic) or poisoned it.
    fn queue(&self) -> Option<std::sync::MutexGuard<'_, FillQueue>> {
        if self.thread.as_ref().is_none_or(|t| t.is_finished()) {
            return None;
        }
        self.shared.queue.lock().ok()
    }

    /// The staging buffer the arena copies read from; `None` in the unit tests' host memory.
    fn buffer(&self) -> Option<&dyn Buffer> {
        match &self.memory {
            FillMemory::Gpu(b) => Some(b.as_ref()),
            #[cfg(test)]
            FillMemory::Host(_) => None,
        }
    }

    /// Queue `jobs` for reading.
    fn post(&self, jobs: Vec<FillJob>) -> bool {
        let Some(mut q) = self.queue() else {
            return false;
        };
        q.jobs.extend(jobs);
        drop(q);
        self.shared.wake.notify_all();
        true
    }

    /// Take back every queued job the reader has not started.
    fn cancel_queued(&self) -> Option<Vec<FillJob>> {
        Some(self.queue()?.jobs.drain(..).collect())
    }

    /// Take every read the reader has finished.
    fn take_ready(&self) -> Option<Vec<FillReady>> {
        Some(std::mem::take(&mut self.queue()?.ready))
    }

    /// Return staging slots whose bytes nothing will read again. Each must be held — taken by
    /// the reader and not released since — which debug builds check.
    fn release(&self, slots: impl IntoIterator<Item = usize>) -> bool {
        let Some(mut q) = self.queue() else {
            return false;
        };
        for slot in slots {
            debug_assert!(
                slot < self.n_slots && !q.free.contains(&slot),
                "fill staging slot {slot} released while not held"
            );
            q.free.push(slot);
        }
        drop(q);
        self.shared.wake.notify_all();
        true
    }
}

impl Drop for FillReader {
    fn drop(&mut self) {
        // Poison-tolerant: the reader may have died holding the lock, and stopping must not panic.
        self.shared
            .queue
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .stop = true;
        self.shared.wake.notify_all();
        if let Some(t) = self.thread.take() {
            // A reader that panicked was reported when the session found it gone
            // (`MoePagerSession::fill_reader_died`); joining is all that is left to do with it.
            let _panicked = t.join().is_err();
        }
    }
}

/// A background fill reader [`MoePagerSession::end_forward`] stopped using. Dropping it stops the
/// reader thread, waiting for a read in progress, and then frees its staging memory — so drop it
/// once the session's lock is released.
#[must_use = "dropping it waits for the reader; drop it outside the session's lock"]
pub struct StoppedFillReader(Option<FillReader>);

/// [`MoePagerSession`]'s background filling — see [`MoePagerSession::request_fills`].
#[derive(Default)]
struct Fills {
    /// Started by the first request; stopped by a forward that asked for nothing
    /// ([`MoePagerSession::end_forward`]).
    reader: Option<FillReader>,
    /// Filling is off for the rest of the session — the reader died, or could not be started —
    /// which was reported once.
    off: bool,
    /// `(pool, block)` of every job posted to the reader and not yet taken back.
    in_flight: std::collections::HashSet<(usize, BlockId)>,
    /// Per layer, keyed by its first block id (`ExpertSource::layer_base`).
    layers: HashMap<u32, LayerFill>,
    /// Staging slots whose arena copy went into recording `.0` (a `Recorder::serial`), held until
    /// that recording is known to have completed ([`MoePagerSession::fills_copied`]) or never to
    /// run ([`MoePagerSession::forget_unsubmitted`]).
    staged: Vec<(u64, usize)>,
    /// Whether a layer asked for fills since the last [`MoePagerSession::end_forward`].
    asked: bool,
}

/// One layer's fill state.
#[derive(Default)]
struct LayerFill {
    /// [`MoePagerSession::demand_misses`] at this layer's previous request — the demand gate.
    quiet: Option<u64>,
    /// The next local expert id a request looks at: every one before it was resident or asked
    /// for when a request passed it, unless a cancel moved the cursor back.
    cursor: u32,
    /// This layer's jobs in [`Fills::in_flight`].
    in_flight: usize,
}

// ─── Read-ahead of expert bytes (stream-only tier) ────────────────────────────────────────────
//
// On a stream-only tier (`HostPager::stream_only`, unified memory) a routed-decode miss is a disk
// read made by the forward thread while the GPU waits. `Prefetch` moves those reads onto
// background threads: expert bytes are read into host `Vec`s ahead of the staging loop, which then
// copies a block from memory instead of reading it. The threads read through `HostPager::read`
// and touch nothing else: not the session (so never its lock), not the arenas, not the device.
// Bytes are the model file's, which never change, so a block read ahead cannot go stale.

/// A routed set of at most this many ids is a decode token's (`n_used` experts of one row), the
/// case read-ahead serves. Wider sets (a small prefill chunk) are staged as before.
const ROUTED_DECODE_MAX_IDS: usize = 16;

/// A `usize` setting read from the environment, or `default` when unset or unparsable.
fn env_usize(name: &str, default: usize) -> usize {
    std::env::var(name)
        .ok()
        .and_then(|v| v.trim().parse().ok())
        .unwrap_or(default)
}

/// `(pool index, block)`: the block ids of different pools name different bytes.
type PrefetchKey = (usize, BlockId);

/// One block the read-ahead is asked for: `len` bytes of block `key.1`, read through `host`.
struct PrefetchJob {
    key: PrefetchKey,
    host: Arc<HostPager>,
    len: usize,
}

enum PrefetchSlot {
    /// Asked for, no thread has started it.
    Queued,
    /// A thread is reading it.
    Reading,
    /// Read, waiting to be used.
    Ready(Vec<u8>),
}

struct PrefetchEntry {
    slot: PrefetchSlot,
    /// The block's length, counted against the budget from the request on.
    len: usize,
    /// Asked for from an earlier token's routing rather than from this layer's own.
    predicted: bool,
}

/// Read-ahead counters since the session was created, printed in the `[moe diag]` line.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct PrefetchStats {
    /// Blocks accepted for reading ahead, and how many of them were predictions.
    pub requested: u64,
    pub requested_predicted: u64,
    /// Misses served from a block read ahead, and how many of those were predictions.
    pub used: u64,
    pub used_predicted: u64,
    /// Blocks read and dropped unused, to make room for another.
    pub wasted: u64,
    /// Background reads that failed; the miss that needed one read the block itself.
    pub failed: u64,
    /// Requests not taken, or queued ones cancelled, because the budget was full.
    pub refused: u64,
    /// Blocks still queued when a miss needed them: the forward thread read them itself.
    pub stolen: u64,
    /// Misses that waited for a read in progress, and for how long in total.
    pub waits: u64,
    pub waited_ns: u64,
}

#[derive(Default)]
struct PrefetchState {
    entries: HashMap<PrefetchKey, PrefetchEntry>,
    queue: std::collections::VecDeque<PrefetchJob>,
    /// Keys of the `Ready` entries, oldest first: the order they are dropped in for room.
    ready: std::collections::VecDeque<PrefetchKey>,
    /// Sum of every entry's `len`, whatever its state. Never above the budget.
    bytes: usize,
    stop: bool,
    stats: PrefetchStats,
}

impl PrefetchState {
    fn remove(&mut self, key: PrefetchKey) -> Option<PrefetchEntry> {
        let e = self.entries.remove(&key)?;
        self.bytes -= e.len;
        Some(e)
    }

    /// Make room for `len` more bytes under `budget`: drop blocks read and not yet used, oldest
    /// first, then — for a block a miss is about to need (`!predicted`) — cancel queued
    /// predictions, newest first. `false` if that is not enough; a read in progress is never
    /// cancelled.
    fn make_room(&mut self, len: usize, budget: usize, predicted: bool) -> bool {
        while self.bytes + len > budget {
            if let Some(key) = self.ready.pop_front() {
                self.remove(key);
                self.stats.wasted += 1;
            } else if let Some(i) = (!predicted)
                .then(|| {
                    self.queue
                        .iter()
                        .rposition(|j| self.entries.get(&j.key).is_some_and(|e| e.predicted))
                })
                .flatten()
            {
                let job = self.queue.remove(i).expect("position just found");
                self.remove(job.key);
                self.stats.refused += 1;
            } else {
                return false;
            }
        }
        true
    }
}

struct PrefetchShared {
    state: Mutex<PrefetchState>,
    /// Signalled when a job is queued or the threads are told to stop.
    work: std::sync::Condvar,
    /// Signalled when a read ends, well or not.
    done: std::sync::Condvar,
}

impl PrefetchShared {
    /// The state, poison or not: no code panics while it holds this lock with the state half
    /// changed, and a miss must never be left waiting on a lock a dead thread poisoned.
    fn lock(&self) -> std::sync::MutexGuard<'_, PrefetchState> {
        self.state
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
    }
}

/// Which layers' routing the last tokens used, for [`MoePagerSession::prefetch_predicted`]: per
/// layer (keyed by its first role's tensor), its roles' tensors and the routed ids of its most
/// recent tokens, newest last.
type RoutedHistory = HashMap<usize, (Vec<usize>, std::collections::VecDeque<Vec<u32>>)>;

/// The read-ahead cache: expert bytes read by background threads, bounded by `budget` bytes.
struct Prefetch {
    shared: Arc<PrefetchShared>,
    budget: usize,
    n_threads: usize,
    /// How many past tokens' routing a prediction looks at; 0 = no prediction.
    history: usize,
    routed: RoutedHistory,
    /// Started by the first request, so a model that never streams starts none.
    threads: Vec<std::thread::JoinHandle<()>>,
}

impl Prefetch {
    /// The read-ahead the environment asks for: `INFR_PREFETCH_MB` (default `default_mb`; 0 =
    /// none), `INFR_PREFETCH_THREADS` (default 4), `INFR_PREFETCH_HISTORY` (tokens of routing a
    /// prediction looks back over; default 1, 0 = pair reads only).
    fn from_env(default_mb: usize) -> Option<Self> {
        let budget = env_usize("INFR_PREFETCH_MB", default_mb).saturating_mul(1 << 20);
        (budget > 0).then(|| {
            Self::new(
                budget,
                env_usize("INFR_PREFETCH_THREADS", 4),
                env_usize("INFR_PREFETCH_HISTORY", 1),
            )
        })
    }

    fn new(budget: usize, n_threads: usize, history: usize) -> Self {
        Self {
            shared: Arc::new(PrefetchShared {
                state: Mutex::new(PrefetchState::default()),
                work: std::sync::Condvar::new(),
                done: std::sync::Condvar::new(),
            }),
            budget,
            n_threads: n_threads.max(1),
            history,
            routed: HashMap::new(),
            threads: Vec::new(),
        }
    }

    /// Ask for `jobs` to be read in the background, in order. One already asked for is not asked
    /// for twice. Blocks a miss is about to need (`!predicted`) go ahead of queued predictions.
    /// A job that does not fit the budget is dropped: its miss reads the block itself.
    fn request(&mut self, jobs: Vec<PrefetchJob>, predicted: bool) {
        if jobs.is_empty() {
            return;
        }
        let mut accepted = Vec::with_capacity(jobs.len());
        let mut st = self.shared.lock();
        for job in jobs {
            if let Some(e) = st.entries.get_mut(&job.key) {
                if !predicted && e.predicted && matches!(e.slot, PrefetchSlot::Queued) {
                    // A queued prediction this layer now needs: move it to the front.
                    e.predicted = false;
                    if let Some(i) = st.queue.iter().position(|j| j.key == job.key) {
                        accepted.push(st.queue.remove(i).expect("position just found"));
                    }
                }
                continue;
            }
            if job.len > self.budget || !st.make_room(job.len, self.budget, predicted) {
                st.stats.refused += 1;
                continue;
            }
            st.entries.insert(
                job.key,
                PrefetchEntry {
                    slot: PrefetchSlot::Queued,
                    len: job.len,
                    predicted,
                },
            );
            st.bytes += job.len;
            st.stats.requested += 1;
            st.stats.requested_predicted += u64::from(predicted);
            accepted.push(job);
        }
        if accepted.is_empty() {
            return;
        }
        if predicted {
            st.queue.extend(accepted);
        } else {
            for job in accepted.into_iter().rev() {
                st.queue.push_front(job);
            }
        }
        drop(st);
        self.start_threads();
        self.shared.work.notify_all();
    }

    /// Start the reader threads, once. If none can be started, what was queued stays queued and
    /// each miss that needs one of those blocks takes it back and reads it itself ([`Self::take`]).
    fn start_threads(&mut self) {
        if !self.threads.is_empty() {
            return;
        }
        for i in 0..self.n_threads {
            let shared = Arc::clone(&self.shared);
            match std::thread::Builder::new()
                .name(format!("infr-moe-prefetch-{i}"))
                .spawn(move || Self::run(&shared))
            {
                Ok(t) => self.threads.push(t),
                Err(e) => {
                    tracing::warn!("moe pager: read-ahead thread not started: {e}");
                    break;
                }
            }
        }
    }

    fn run(shared: &PrefetchShared) {
        loop {
            let job = {
                let mut st = shared.lock();
                loop {
                    if st.stop {
                        return;
                    }
                    if let Some(job) = st.queue.pop_front() {
                        if let Some(e) = st.entries.get_mut(&job.key) {
                            e.slot = PrefetchSlot::Reading;
                        }
                        break job;
                    }
                    st = shared
                        .work
                        .wait(st)
                        .unwrap_or_else(std::sync::PoisonError::into_inner);
                }
            };
            // A read that panics counts as failed: the entry must leave `Reading` whatever
            // happens, or the miss waiting on it would wait forever.
            let bytes = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                let mut v = vec![0u8; job.len];
                job.host.read(job.key.1, &mut v).map(|_| v)
            }))
            .ok()
            .and_then(|r| r.ok());
            let mut st = shared.lock();
            match bytes {
                Some(v) => {
                    if let Some(e) = st.entries.get_mut(&job.key) {
                        e.slot = PrefetchSlot::Ready(v);
                        st.ready.push_back(job.key);
                    }
                }
                None => {
                    st.remove(job.key);
                    st.stats.failed += 1;
                }
            }
            drop(st);
            shared.done.notify_all();
        }
    }

    /// Take `key`'s bytes if they were read ahead, waiting for a read in progress. `None` — the
    /// caller reads the block itself — if it was never asked for, its read failed, or no thread
    /// had started it (it is then withdrawn, so that it is not read twice).
    fn take(&self, key: PrefetchKey) -> Option<Vec<u8>> {
        let mut st = self.shared.lock();
        let mut waited: Option<std::time::Instant> = None;
        let taken = loop {
            match st.entries.get(&key).map(|e| &e.slot) {
                None => break None,
                Some(PrefetchSlot::Queued) => {
                    st.remove(key);
                    st.queue.retain(|j| j.key != key);
                    st.stats.stolen += 1;
                    break None;
                }
                Some(PrefetchSlot::Reading) => {
                    waited.get_or_insert_with(std::time::Instant::now);
                    st = self
                        .shared
                        .done
                        .wait(st)
                        .unwrap_or_else(std::sync::PoisonError::into_inner);
                }
                Some(PrefetchSlot::Ready(_)) => {
                    let e = st.remove(key).expect("entry just seen");
                    st.ready.retain(|k| *k != key);
                    st.stats.used += 1;
                    st.stats.used_predicted += u64::from(e.predicted);
                    let PrefetchSlot::Ready(v) = e.slot else {
                        unreachable!("matched Ready under the same lock");
                    };
                    break Some(v);
                }
            }
        };
        if let Some(t) = waited {
            st.stats.waits += 1;
            st.stats.waited_ns += u64::try_from(t.elapsed().as_nanos()).unwrap_or(u64::MAX);
        }
        taken
    }

    /// The counters, and the bytes held or being read right now.
    fn stats(&self) -> (PrefetchStats, usize) {
        let st = self.shared.lock();
        (st.stats, st.bytes)
    }
}

impl Drop for Prefetch {
    fn drop(&mut self) {
        self.shared.lock().stop = true;
        self.shared.work.notify_all();
        for t in self.threads.drain(..) {
            // The threads catch a panicking read themselves; joining is all that is left.
            let _panicked = t.join().is_err();
        }
    }
}

/// Produce the bytes of a stream-only miss into `dst`: from the read-ahead when it has the block
/// (waiting for a read in progress), otherwise — never asked for, failed, not started — by the
/// synchronous read a miss always made. Either way `dst`'s front holds exactly what
/// `HostPager::fill` writes: the read-ahead reads the same block descriptor through
/// `HostPager::read`, at the length the tier registered for it.
fn fill_stream_miss(
    prefetch: Option<&Prefetch>,
    host: &HostPager,
    key: PrefetchKey,
    dst: &mut [u8],
) -> Result<()> {
    if let Some(bytes) = prefetch.and_then(|p| p.take(key)) {
        if let Some(front) = dst.get_mut(..bytes.len()) {
            front.copy_from_slice(&bytes);
            return Ok(());
        }
    }
    host.fill(key.1, dst).map(|_| ())
}

/// One pool's spec in [`MoePagerLayout`]: slot counts are INDEPENDENT per pool. Each pool's arena
/// is a `bufferDeviceAddress` buffer (`48ad9c1`) addressed by 64-bit pointer — no per-arena
/// `maxStorageBufferRange` ceiling — but per-pool sizing
/// still matters because of unequal per-expert sizes (Scout: gate/up 13.8 MB, down 18 MB): a
/// shared slot count is dragged down to fit the LARGEST pool's per-slot bytes within the VRAM
/// budget and strands budget the smaller pools could have used as real hit rate (Scout: uniform
/// 238 slots everywhere left ~6 GB of a 19 GB budget unused; per-pool sizing gives gate/up 312
/// each). Each pool has its own LRU/LUT and `stage_role` resolves pools independently, so unequal
/// counts are correctness-neutral — a pool with fewer slots just misses more often. Computed by
/// the caller (budget-driven count, then per-pool split — see `seam::mod`'s placement policy).
pub struct MoePoolSpec {
    pub role: Role,
    pub slot_bytes: usize,
    pub n_slots: usize,
    /// This pool's host DRAM tier, or `None` to keep every miss on the mmap (the fast path).
    /// Registered with one block per (layer, expert) under the same global id the arena uses, so
    /// the two tiers need no mapping between them — see [`ExpertBytes::Host`].
    pub host: Option<Arc<HostPager>>,
}

/// Fixed layout for [`MoePagerSession::new`] — sizes every arena/LUT UP FRONT, before any tensor
/// is registered. This split (layout now, registration per tensor later) matters for sequencing:
/// the session must exist and answer `is_paged`/`Backend::moe_paged` truthy BEFORE the seam's
/// weight-load closure runs (so a paged tensor's placeholder buffer is recognized the very first
/// time the adapter executes a graph, not just after the whole model is loaded) — see
/// `infr-llama`'s `generate_dense_vulkan_session` for the call order this enables.
pub struct MoePagerLayout {
    /// Total distinct experts nameable per pool's LUT = `n_paged_layers * n_expert` — the GLOBAL
    /// id space every pool shares (a pool only ever resolves ids of the layers registered into
    /// it; other layers' entries stay `NOT_RESIDENT`).
    pub n_blocks: usize,
    pub pools: Vec<MoePoolSpec>,
    /// Total bytes for the pinned upload ring (two fence-rotated halves — see
    /// [`MoePagerSession`]'s `ring` field). `0` picks the default
    /// ([`ring_bytes`]); either way each half is floored at the largest pool slot so one
    /// miss always fits. The seam's budget math subtracts this before splitting arena shares.
    pub ring_bytes: usize,
}

/// Upload-ring sizing policy — pure budget arithmetic, so it lives in the shared seam
/// ([`infr_core::pager::ring_bytes`], which owns the doc and the boundary tests). Re-exported
/// under this crate's old path because the ring it sizes is a Vulkan buffer pair and every call
/// site here reads better next to them. The `paging.ring` override comes off the backend's
/// `Config` (`INFR_PAGER_RING`), so the caller passes it in.
pub use infr_core::pager::ring_bytes;

impl MoePagerSession {
    /// [`GpuPager::forget_unsubmitted`] over every pool: recording `serial` is being discarded.
    /// The fill staging slots its copies would have read are free again.
    pub fn forget_unsubmitted(&mut self, serial: u64) {
        for p in &mut self.pools {
            p.pager.forget_unsubmitted(serial);
        }
        self.release_staged_fills(|s| s == serial);
    }

    pub fn new(vk: &VulkanBackend, layout: MoePagerLayout) -> Result<Self> {
        let mut pools = Vec::with_capacity(layout.pools.len());
        let mut max_slot = 4usize;
        let trace = TraceFile::for_config(vk.cfg().paging.trace.as_deref())?;
        for spec in &layout.pools {
            // MoE pools are pointer-addressed (`bufferDeviceAddress`) — no per-arena SSBO cap.
            // A pool streamed straight from the disk (no host cache below it) can take its misses
            // straight into a mapped arena (`direct_cache_enabled`).
            let streams = spec.host.as_ref().is_some_and(|h| !h.caches());
            let mut pager = if streams && direct_cache_enabled() {
                GpuPager::new_host_mapped(vk, layout.n_blocks, spec.n_slots, spec.slot_bytes)?
            } else {
                GpuPager::new(vk, layout.n_blocks, spec.n_slots, spec.slot_bytes)?
            };
            if let Some(t) = &trace {
                let label = format!("moe {}/{}B", spec.role.name(), spec.slot_bytes);
                if let Some(h) = &spec.host {
                    h.trace_to(t, format!("{label} host"), layout.n_blocks)?;
                }
                pager.trace_to(
                    t,
                    PoolInfo {
                        tier: Tier::Vram,
                        label,
                        n_blocks: layout.n_blocks,
                    },
                )?;
            }
            pools.push(Pool {
                role: spec.role,
                slot_bytes: spec.slot_bytes,
                pager,
                host: spec.host.clone(),
                registered: 0,
                blocks: 0..u32::MAX,
            });
            max_slot = max_slot.max(spec.slot_bytes);
        }
        // Read-ahead into Vecs only adds a copy when misses land straight in a mapped arena
        // (measured on Adreno 830: 5.5 → 6.2 tok/s without it), so it is off there by default.
        let prefetch_default_mb =
            if pools.iter().any(|p: &Pool| p.pager.is_host_mapped()) { 0 } else { 256 };
        // Each ring half must hold the largest slot, or `touch_staged` could never make progress
        // on that pool (the adapter rotates halves when one fills; a slot bigger than a half
        // would fit in neither).
        let ring_total = if layout.ring_bytes > 0 {
            layout.ring_bytes
        } else {
            // 0 budget → the clamp floor; the configured `paging.ring` override still wins.
            ring_bytes(0, vk.cfg().paging.ring)
        };
        let ring_half_bytes = (ring_total / 2).max(max_slot);
        let ring = vk.alloc_uninit(2 * ring_half_bytes, BufferUsage::Staging)?;
        // One graph's windows = paged layers x roles x n_expert words (Scout: 48 x 3 x 16 = 2.3k)
        // — 64k words (256 KiB) leaves an order of magnitude of headroom; `lut_window` hard-errors
        // on overflow rather than wrapping into a region an in-flight segment may still read.
        let tape_words = 64 * 1024;
        let tape = vk.alloc_uninit(tape_words * 4, BufferUsage::Staging)?;
        Ok(Self {
            pools,
            sources: HashMap::new(),
            aliases: HashMap::new(),
            ring,
            ring_half_bytes,
            tape,
            tape_words,
            print_stats: vk.cfg().paging.stats,
            trace_failure_reported: false,
            fills: Fills::default(),
            prefetch: Prefetch::from_env(prefetch_default_mb),
            experts_split: false,
        })
    }

    /// Mark the slots' Q4_0 expert matrices as split (an expert pack written split).
    pub fn set_experts_split(&mut self, split: bool) {
        self.experts_split = split;
    }

    /// Whether the slots' Q4_0 expert matrices are split ([`Self::set_experts_split`]).
    pub fn experts_split(&self) -> bool {
        self.experts_split
    }

    /// The read-ahead jobs for the experts `local_ids` of `buf_id`'s layer that are absent from
    /// its pool — none unless the layer is read through a stream-only tier, the one whose misses
    /// are disk reads on the forward thread.
    fn prefetch_jobs(&self, buf_id: usize, local_ids: &[u32]) -> Vec<PrefetchJob> {
        let Some((_, pool, src, n_expert)) = self.sources.get(&buf_id) else {
            return Vec::new();
        };
        let p = &self.pools[*pool];
        let Some(host) = p.host.as_ref().filter(|h| !h.caches()) else {
            return Vec::new();
        };
        if !matches!(src.bytes, ExpertBytes::Host) {
            return Vec::new();
        }
        local_ids
            .iter()
            .filter(|&&lid| lid < *n_expert)
            .map(|&lid| src.layer_base + lid)
            .filter(|&id| !p.pager.is_resident(id))
            .filter_map(|id| {
                Some(PrefetchJob {
                    key: (*pool, id),
                    host: Arc::clone(host),
                    len: host.block_bytes(id)?,
                })
            })
            .collect()
    }

    /// A decode layer's routed ids are known (`local_ids`, just read back) and nothing is staged
    /// yet: ask the read-ahead for the absent experts of EVERY role (`roles`, the layer's tensors
    /// in staging order) at once, so that the down block of an expert is read while its gate block
    /// is staged, and remember the routing for the next tokens' [`Self::prefetch_predicted`].
    /// Does nothing when read-ahead is off or `local_ids` is wider than one decode token's.
    pub fn prefetch_routed(&mut self, roles: &[usize], local_ids: &[u32]) {
        if self.prefetch.is_none() || local_ids.len() > ROUTED_DECODE_MAX_IDS {
            return;
        }
        let jobs: Vec<PrefetchJob> = roles
            .iter()
            .flat_map(|&buf_id| self.prefetch_jobs(buf_id, local_ids))
            .collect();
        let Some(prefetch) = self.prefetch.as_mut() else {
            return;
        };
        prefetch.request(jobs, false);
        let (Some(&layer), true) = (roles.first(), prefetch.history > 0) else {
            return;
        };
        let (layer_roles, recent) = prefetch.routed.entry(layer).or_default();
        *layer_roles = roles.to_vec();
        recent.push_back(local_ids.to_vec());
        while recent.len() > prefetch.history {
            recent.pop_front();
        }
    }

    /// Ask the read-ahead, ahead of any layer's blocking drain, for the experts the last tokens
    /// routed to ([`Self::prefetch_routed`]) that are no longer resident — every layer's, in layer
    /// order, each expert's roles together. Called once per decode forward, at its first layer
    /// that needs a readback, so the reads run while the GPU computes the layers before theirs.
    /// A prediction: what it reads and no token asks for is dropped when the budget needs the room.
    pub fn prefetch_predicted(&mut self) {
        let Some(prefetch) = self.prefetch.as_ref() else {
            return;
        };
        let mut jobs: Vec<PrefetchJob> = Vec::new();
        for (roles, recent) in prefetch.routed.values() {
            let mut ids: Vec<u32> = recent.iter().flatten().copied().collect();
            ids.sort_unstable();
            ids.dedup();
            for &buf_id in roles {
                jobs.extend(self.prefetch_jobs(buf_id, &ids));
            }
        }
        // Block ids ascend with the layer in every pool, so this is layer order, and an expert's
        // roles (same id, different pools) end up side by side.
        jobs.sort_by_key(|j| (j.key.1, j.key.0));
        if let Some(prefetch) = self.prefetch.as_mut() {
            prefetch.request(jobs, true);
        }
    }

    /// The read-ahead's counters and the bytes it holds now, or `None` when it is off.
    pub fn prefetch_stats(&self) -> Option<(PrefetchStats, usize)> {
        self.prefetch.as_ref().map(Prefetch::stats)
    }

    /// Register one paged layer's `role` tensor — called from the seam's weight-load closure
    /// (once per paged `_exps` tensor) instead of uploading it. `buf_id` is the placeholder
    /// buffer's identity (see [`buffer_identity`]); `source` is where its bytes actually live.
    /// The pool is picked by `(role, source.stride_bytes)` — errors if the layout has no matching
    /// pool (a seam sizing bug: the layout enumeration and this registration must derive the slot
    /// size from the same tensor bytes).
    ///
    /// `n_expert` is how many experts this layer's bank holds, checked against the tier below when
    /// there is one: every one of the layer's blocks must already be registered there, or a routed
    /// id would fail only later, mid-generation, on the first miss that names it.
    pub fn register(
        &mut self,
        role: Role,
        buf_id: usize,
        source: ExpertSource,
        n_expert: usize,
    ) -> Result<()> {
        let pool = self
            .pools
            .iter()
            .position(|p| {
                p.role == role
                    && p.slot_bytes == source.stride_bytes
                    && p.blocks.contains(&source.layer_base)
            })
            .ok_or_else(|| {
                be(format!(
                    "moe pager: no ({:?}, {} B/expert) pool in the layout for this tensor",
                    role, source.stride_bytes,
                ))
            })?;
        // The layer is one block group of its pool, which is what makes the decode fast path's
        // residency check and recency upkeep one call per layer instead of one per expert
        // (`all_resident`, `touch_all_hits`). Its experts must be exactly one group.
        if n_expert == 0 || !source.layer_base.is_multiple_of(n_expert as u32) {
            return Err(be(format!(
                "moe pager: layer base {} is not a whole number of {n_expert}-expert layers",
                source.layer_base
            )));
        }
        self.pools[pool].pager.group_by(n_expert as u32)?;
        if matches!(source.bytes, ExpertBytes::Host) {
            let host = self.pools[pool].host.as_ref().ok_or_else(|| {
                be(format!(
                    "moe pager: pool ({role:?}, {} B) has no host tier for a host-backed bank",
                    source.stride_bytes,
                ))
            })?;
            for e in 0..n_expert as u32 {
                let id = source.layer_base + e;
                match host.block_bytes(id) {
                    Some(n) if n == source.stride_bytes => {}
                    other => {
                        return Err(be(format!(
                            "moe pager: expert block {id} is {other:?} bytes in the host tier, \
                             expected {}",
                            source.stride_bytes
                        )))
                    }
                }
            }
        }
        if let Some((_, old_pool, _, old_n)) = self
            .sources
            .insert(buf_id, (role, pool, source, n_expert as u32))
        {
            self.pools[old_pool].registered -= old_n as usize;
        }
        self.pools[pool].registered += n_expert;
        Ok(())
    }

    /// Whether `buf_id` (see [`buffer_identity`]) is a registered paged tensor of `role` — the
    /// adapter's per-`MoeFfn` dispatch check.
    pub fn is_paged(&self, role: Role, buf_id: usize) -> bool {
        self.sources.get(&buf_id).is_some_and(|(r, ..)| *r == role)
            || self.aliases.get(&buf_id).is_some_and(|(r, ..)| *r == role)
    }

    /// For each of `local_ids` (one layer's routed experts), whether it is resident in
    /// `buf_id`'s pool right now — what splits a decode layer's experts into the ones the GPU can
    /// compute at once and the ones it must wait for.
    pub fn resident_mask(&self, buf_id: usize, local_ids: &[u32]) -> Result<Vec<bool>> {
        let (_, pool, src, _) = self
            .sources
            .get(&buf_id)
            .ok_or_else(|| be("moe pager: residency query on an unregistered buffer"))?;
        let pager = &self.pools[*pool].pager;
        Ok(local_ids
            .iter()
            .map(|&lid| pager.is_resident(src.layer_base + lid))
            .collect())
    }

    /// Make pool `pool` take only the layers whose `layer_base` lies in `blocks` (see the
    /// `Pool::blocks` field). Call before registering any bank.
    pub fn restrict_pool(&mut self, pool: usize, blocks: std::ops::Range<u32>) -> Result<()> {
        let p = self
            .pools
            .get_mut(pool)
            .ok_or_else(|| be(format!("moe pager: no pool {pool} to restrict")))?;
        p.blocks = blocks;
        Ok(())
    }

    /// Register `buf_id` as a bank stored inside `host_buf_id`'s slots at `byte_offset` (see the
    /// `aliases` field). `host_buf_id` must already be registered, and the slice must fit its
    /// slot.
    pub fn register_alias(
        &mut self,
        role: Role,
        buf_id: usize,
        host_buf_id: usize,
        byte_offset: usize,
        slice_bytes: usize,
    ) -> Result<()> {
        let slot = self.pool_of(host_buf_id)?.slot_bytes;
        if byte_offset % 4 != 0 || byte_offset + slice_bytes > slot {
            return Err(be(format!(
                "moe pager: a {slice_bytes}-byte slice at {byte_offset} does not fit a \
                 {slot}-byte slot (or is not word aligned)"
            )));
        }
        self.aliases.insert(buf_id, (role, host_buf_id, byte_offset));
        Ok(())
    }

    /// The registered bank `buf_id` lives inside, if it is an alias (see `aliases`).
    pub fn alias_of(&self, buf_id: usize) -> Option<usize> {
        self.aliases.get(&buf_id).map(|&(_, host, _)| host)
    }

    /// The shared upload ring / its per-half capacity (see the `ring` field's doc). The CURSOR
    /// into it lives with the adapter's per-execute stream state, not here.
    pub fn ring(&self) -> &dyn Buffer {
        self.ring.as_ref()
    }

    pub fn ring_half_bytes(&self) -> usize {
        self.ring_half_bytes
    }

    /// The LUT tape buffer every windowed dispatch binds (see the `tape` field's doc).
    pub fn tape(&self) -> &dyn Buffer {
        self.tape.as_ref()
    }

    /// Whether ALL `n_expert` experts of `buf_id`'s layer are resident in its pool — the
    /// no-readback inline gate for a small-m (decode) layer: when true, any routing the GPU
    /// picks is covered, so the host needs no routing knowledge at all. O(1): the layer is one
    /// block group of its pool, whose resident count the pager keeps (`Pager::group_is_resident`).
    /// `false` for an unregistered buffer, or an `n_expert` other than the layer registered with.
    pub fn all_resident(&self, buf_id: usize, n_expert: usize) -> bool {
        let buf_id = self.alias_of(buf_id).unwrap_or(buf_id);
        match self.sources.get(&buf_id) {
            Some((_, pool, src, n)) if *n as usize == n_expert => {
                self.pools[*pool].pager.is_group_resident(src.layer_base)
            }
            _ => false,
        }
    }

    /// Recency upkeep for an inline-recorded (no-readback) layer, in one call: the layer's
    /// experts are touched as one group (`Pager::touch_group`), which leaves the pool exactly as
    /// an MRU touch of every one of them in id order would — the same hits counted and the same
    /// recency order — without the per-expert work. Callers gate on [`Self::all_resident`]; a
    /// layer that is not wholly resident is an error, and touches nothing. No uploads and no LUT
    /// mutation (the property that makes inline recording safe while earlier segments are still in
    /// flight).
    ///
    /// The upkeep is what keeps a layer used every token wholly resident: a miss elsewhere evicts
    /// the least recently used block, and without it a fully resident layer's experts would age
    /// from the moment it last missed, become the victims, and send the layer down the split path
    /// (a blocking readback) on its next token. It is not what makes the step safe to record —
    /// the batch opened here is closed by the next `begin_batch` on the pool before any touch, and
    /// the slots the window names are ordered against later copies by the adapter's barriers.
    pub fn touch_all_hits(&mut self, buf_id: usize, n_expert: usize) -> Result<()> {
        let (_, pool, src, n) = self
            .sources
            .get(&buf_id)
            .ok_or_else(|| be("moe pager: touch on an unregistered buffer"))?;
        if *n as usize != n_expert {
            return Err(be(format!(
                "moe pager: touch of {n_expert} experts on a {n}-expert layer"
            )));
        }
        let layer_base = src.layer_base;
        let pager = &mut self.pools[*pool].pager;
        pager.begin_batch();
        if !pager.pager.touch_group(layer_base) {
            return Err(be(format!(
                "moe pager: touch_all_hits on layer base {layer_base}, which is not wholly \
                 resident (the all_resident gate was not checked)"
            )));
        }
        Ok(())
    }

    /// Open a touch batch on `buf_id`'s pool — call once per (layer, role) residency resolution,
    /// BEFORE the first [`Self::stage_role`] call of that batch (rotations re-call `stage_role`
    /// WITHIN the same batch; the epoch protection must span them).
    pub fn begin_batch(&mut self, buf_id: usize) -> Result<()> {
        let (_, pool, ..) = self
            .sources
            .get(&buf_id)
            .ok_or_else(|| be("moe pager: begin_batch on an unregistered buffer"))?;
        self.pools[*pool].pager.begin_batch();
        Ok(())
    }

    /// Stage `local_ids`' residency for `buf_id`'s layer through `rec`-recorded ring→arena
    /// copies: hits are marked MRU, misses memcpy into the ring at `half_base + *cursor` and
    /// record the slot copy ([`GpuPager::touch_staged`]). Stops when the current ring half can't
    /// hold the next miss and returns how many ids were FULLY staged — the caller rotates the
    /// ring (submitting the recorder, fencing the half) and re-calls with the remainder; an
    /// expert's bytes are never split across a rotation. Progress is guaranteed: a half holds at
    /// least one slot of every pool (asserted at construction).
    ///
    /// Within-batch eviction safety (`infr_core::pager::Pager`'s invariant) holds across
    /// rotations: a rotation performs no touches, and every id staged earlier in this batch is
    /// MRU-protected from the batch's later touches exactly as in the one-shot path.
    /// `scan` selects the residency policy: `true` = the touch-all full-set sweep (batched
    /// prefill) → scan-resistant cold-end insertion; `false` = classic LRU (decode's routed-only
    /// readback path). See `infr_core::pager::Pager::touch_cold`.
    #[allow(clippy::too_many_arguments)]
    pub fn stage_role(
        &mut self,
        rec: &crate::recorder::Recorder<'_>,
        half_base: usize,
        cursor: &mut usize,
        buf_id: usize,
        local_ids: &[u32],
        scan: bool,
    ) -> Result<usize> {
        let (pool_idx, stride, layer_base, bytes_arc) = {
            let (_, pool, src, n_expert) = self
                .sources
                .get(&buf_id)
                .ok_or_else(|| be("moe pager: stage on an unregistered buffer"))?;
            // Refused before anything is touched. On the host-backed path nothing else would
            // catch it: `layer_base + lid` past this layer's experts is a valid block of the NEXT
            // layer, which would be read and cached as if this layer had asked for it.
            if let Some(&lid) = local_ids.iter().find(|&&lid| lid >= *n_expert) {
                return Err(be(format!(
                    "moe pager: expert id {lid} out of range for a {n_expert}-expert layer"
                )));
            }
            let arc = match &src.bytes {
                ExpertBytes::Mmap(a) => Some(Arc::clone(a)),
                ExpertBytes::Host => None,
            };
            (*pool, src.stride_bytes, src.layer_base, arc)
        };
        let bank = bytes_arc.as_ref().map(expert_bytes);
        // Disjoint field borrows (the pool mutably, the ring by ref) — destructure once.
        let Self {
            pools,
            ring,
            ring_half_bytes,
            prefetch,
            ..
        } = self;
        let Pool { pager, host, .. } = &mut pools[pool_idx];
        let half_bytes = *ring_half_bytes;
        debug_assert!(
            half_bytes >= pager.slot_bytes(),
            "ring half smaller than a slot (construction floor violated)"
        );
        // Stream-only tier (unified memory), routed decode: have this role's absent experts read
        // off the disk CONCURRENTLY before the staging loop, which otherwise reads them one at a
        // time on this thread.
        //   - Read-ahead on (the default): they are asked of its background threads here — a
        //     no-op for the ones `prefetch_routed` already asked for — and the loop's misses take
        //     them through `fill_stream_miss`.
        //   - Read-ahead off (INFR_PREFETCH_MB=0): they are read here with rayon into `preread`,
        //     and the loop copies each from memory. INFR_PAR_READ=0 turns that off too.
        // Host-mapped arena (INFR_DIRECT_CACHE): the routed decode misses are read from the disk
        // straight into their slots, in parallel; nothing goes through the ring.
        if bank.is_none() && local_ids.len() <= ROUTED_DECODE_MAX_IDS && pager.is_host_mapped() {
            if let Some(h) = host.as_ref().filter(|h| !h.caches()) {
                let ids: Vec<BlockId> = local_ids.iter().map(|&lid| layer_base + lid).collect();
                let prefetch = prefetch.as_ref();
                pager.touch_direct(
                    &ids,
                    scan,
                    |id| prefetch.and_then(|p| p.take((pool_idx, id))),
                    |id, dst| h.fill(id, dst).map(|_| ()),
                )?;
                return Ok(local_ids.len());
            }
        }
        let mut preread: HashMap<u32, Vec<u8>> = HashMap::new();
        if bank.is_none() && local_ids.len() <= ROUTED_DECODE_MAX_IDS {
            if let Some(h) = host.as_ref().filter(|h| !h.caches()) {
                let mut absent: Vec<u32> = local_ids
                    .iter()
                    .copied()
                    .filter(|&lid| !pager.is_resident(layer_base + lid))
                    .collect();
                absent.sort_unstable();
                absent.dedup();
                if let Some(p) = prefetch.as_mut() {
                    let jobs = absent
                        .iter()
                        .map(|&lid| layer_base + lid)
                        .filter_map(|id| {
                            Some(PrefetchJob {
                                key: (pool_idx, id),
                                host: Arc::clone(h),
                                len: h.block_bytes(id)?,
                            })
                        })
                        .collect();
                    p.request(jobs, false);
                } else if absent.len() > 1 && par_read_enabled() {
                    use rayon::prelude::*;
                    let slot = pager.slot_bytes();
                    let read: Vec<(u32, Vec<u8>)> = absent
                        .par_iter()
                        .map(|&lid| {
                            let mut v = vec![0u8; slot];
                            h.fill(layer_base + lid, &mut v).map(|_| (lid, v))
                        })
                        .collect::<Result<_>>()?;
                    preread.extend(read);
                }
            }
        }
        let prefetch = prefetch.as_ref();
        for (i, &lid) in local_ids.iter().enumerate() {
            let id = layer_base + lid;
            if let Some(v) = preread.get(&lid) {
                if *cursor + pager.slot_bytes() > half_bytes {
                    return Ok(i);
                }
                let ring_off = half_base + *cursor;
                *cursor += pager.touch_staged(rec, ring.as_ref(), ring_off, id, scan, |dst| {
                    let n = v.len().min(dst.len());
                    dst[..n].copy_from_slice(&v[..n]);
                    Ok(())
                })?;
                continue;
            }
            if !pager.is_resident(id) && *cursor + pager.slot_bytes() > half_bytes {
                return Ok(i); // half full — caller rotates and continues from here
            }
            let ring_off = half_base + *cursor;
            // Everything that can be checked without the tier below is checked before the touch
            // (the id range above, the bank slice here); only producing the bytes goes into the
            // miss-only `fill`.
            *cursor += match bank {
                Some(bytes) => {
                    let off = lid as usize * stride;
                    let slice = bytes.get(off..off + stride).ok_or_else(|| {
                        be("moe pager: expert id out of range for this layer's bank")
                    })?;
                    pager.touch_staged(rec, ring.as_ref(), ring_off, id, scan, |dst| {
                        copy_block(slice, dst)
                    })?
                }
                None => {
                    let host = host
                        .as_ref()
                        .ok_or_else(|| be(format!("moe pager: expert {id} has no host tier")))?;
                    if host.caches() {
                        // Tier below, under the SAME insertion policy the arena above uses for this
                        // batch: a full-set prefill sweep inserts cold, a routed decode touch MRU.
                        // It sees only the arena's misses, as the dense path's tier below does.
                        let insert = if scan { Insert::Cold } else { Insert::Mru };
                        pager.touch_staged(rec, ring.as_ref(), ring_off, id, scan, |dst| {
                            copy_block(&host.pin(id, insert)?, dst)
                        })?
                    } else {
                        // Unified memory: nothing is cached below, so read the expert straight
                        // into the ring rather than through an arena that does not exist — one
                        // copy instead of the read-then-copy a host arena would cost. If the
                        // read-ahead already has the block, it is copied from there instead.
                        pager.touch_staged(rec, ring.as_ref(), ring_off, id, scan, |dst| {
                            fill_stream_miss(prefetch, host, (pool_idx, id), dst)
                        })?
                    }
                }
            };
        }
        Ok(local_ids.len())
    }

    /// Whether `buf_id`'s pool has a slot for every expert registered into it (every layer's, not
    /// only this one's) — the condition [`Self::request_fills`] requires. `false` for an
    /// unregistered buffer.
    pub fn holds_every_expert(&self, buf_id: usize) -> bool {
        self.sources
            .get(&buf_id)
            .is_some_and(|(_, pool, ..)| self.pools[*pool].holds_every_block())
    }

    /// Whether the layer whose roles' tensors are `buf_ids` fills: every role's pool holds every
    /// expert registered into it ([`Self::holds_every_expert`]), and filling has not been turned
    /// off (the reader died or could not start).
    pub fn fills_layer(&self, buf_ids: &[usize]) -> bool {
        !self.fills.off && buf_ids.iter().all(|&b| self.holds_every_expert(b))
    }

    /// Ask the background reader for the absent experts of one layer — `buf_ids` are its roles'
    /// tensors — so that a later [`Self::stage_ready_fills`] can admit them and the layer becomes
    /// wholly resident without a token ever routing to them: the decode path with no router
    /// readback ([`Self::all_resident`]). Experts are asked for in id order, every role of one id
    /// before the next, so the layer completes as a unit; each layer keeps a cursor, so a request
    /// looks only at experts it has not passed before. An expert is read from wherever a miss
    /// would read it — the bank in memory or the mapping, or the tier below through
    /// [`HostPager::read`], which neither pins nor keeps a copy there (its pool never evicts, so a
    /// copy below would never be read again) — straight into the reader's staging buffer, on the
    /// reader's thread. The buffer's slots ([`FILL_AHEAD_BYTES`]) bound what is asked for and not
    /// yet admitted. `vk` allocates that buffer on the first request.
    ///
    /// Demand reads come first: a layer's call requests nothing unless no expert was missed, in
    /// any pool, since that layer's previous call — a whole forward, every other layer's routing
    /// included — and a call that finds a miss takes back every request the reader has not
    /// started on. So the reader competes for the drive, and for the host's memory bandwidth, with
    /// a decode that is still warming its routed set for at most the read in progress.
    ///
    /// Refused unless every role's pool has a slot for every expert registered into it
    /// ([`Self::holds_every_expert`]): only then is a fill certain never to evict, nor to take a
    /// slot a routed expert would later have to evict something else to get. Does nothing once
    /// filling is off ([`Self::fills_layer`]); a reader that cannot be started turns it off with a
    /// warning rather than failing the forward, which needs no fill.
    pub fn request_fills(&mut self, vk: &VulkanBackend, buf_ids: &[usize]) -> Result<()> {
        if !buf_ids.iter().all(|&b| self.holds_every_expert(b)) {
            return Err(be(
                "moe pager: fill requested for a pool that cannot hold all its registered experts",
            ));
        }
        // (pool, layer base, expert count, source) per role; registered, per the check above.
        let roles: Vec<(usize, u32, u32, &ExpertSource)> = buf_ids
            .iter()
            .filter_map(|b| self.sources.get(b))
            .map(|(_, pool, src, n)| (*pool, src.layer_base, *n, src))
            .collect();
        let Some(&(_, layer, ..)) = roles.first() else {
            return Ok(());
        };
        if roles.iter().any(|&(_, base, ..)| base != layer) {
            return Err(be(
                "moe pager: fill requested across tensors of different layers",
            ));
        }
        self.fills.asked = true;
        if self.fills.off {
            return Ok(());
        }
        let demand = self.demand_misses();
        let Self { pools, fills, .. } = self;
        let st = fills.layers.entry(layer).or_default();
        if st.quiet.replace(demand) != Some(demand) {
            // A token missed since this layer last asked: take back what the reader has not
            // started on, so it reads nothing more while routed experts are still being read.
            let Some(reader) = &fills.reader else {
                return Ok(());
            };
            let Some(jobs) = reader.cancel_queued() else {
                Self::fill_reader_died(fills);
                return Ok(());
            };
            for job in jobs {
                fills.in_flight.remove(&(job.pool, job.id));
                if let Some(l) = fills.layers.get_mut(&job.layer) {
                    l.in_flight -= 1;
                    l.cursor = l.cursor.min(job.id - job.layer);
                }
            }
            return Ok(());
        }
        if fills.reader.is_none() {
            let slot_bytes = pools.iter().map(|p| p.slot_bytes).max().unwrap_or(4);
            let n_slots = fill_slot_count(slot_bytes);
            // Host memory the GPU reads over the bus (`HostWeights`), not the ReBAR VRAM a
            // `Staging` buffer gets: it stays out of the VRAM budget, and the reader's writes stay
            // off the bus (measured no slower; `docs/plan/06-pager-eviction.md`).
            let started = vk
                .alloc_uninit(n_slots * slot_bytes, BufferUsage::HostWeights)
                .and_then(|b| FillReader::spawn(FillMemory::Gpu(b), slot_bytes, n_slots));
            match started {
                Ok(r) => fills.reader = Some(r),
                Err(e) => {
                    // Fills only save readbacks; a decode without them is the decode as before.
                    Self::fills_off(fills, e);
                    return Ok(());
                }
            }
        }
        let reader = fills.reader.as_ref().expect("started above");
        let mut room = reader
            .n_slots
            .saturating_sub(fills.in_flight.len() + fills.staged.len());
        let st = fills.layers.get_mut(&layer).expect("inserted above");
        let n_expert = roles.iter().map(|&(.., n, _)| n).min().unwrap_or(0);
        if room == 0 {
            return Ok(());
        }
        if st.cursor >= n_expert {
            if st.in_flight > 0 {
                return Ok(()); // every absent expert is asked for already
            }
            // Passed every expert with nothing in flight, yet the layer is not wholly resident
            // (the caller is on the readback arm): something came back out — a fill whose
            // recording was discarded — so look again from the start.
            st.cursor = 0;
        }
        let mut jobs = Vec::new();
        'scan: while st.cursor < n_expert {
            let lid = st.cursor;
            for &(pool_idx, base, _, src) in &roles {
                let pool = &pools[pool_idx];
                let id = base + lid;
                if pool.pager.is_resident(id) || fills.in_flight.contains(&(pool_idx, id)) {
                    continue;
                }
                if room == 0 {
                    break 'scan;
                }
                let from = match &src.bytes {
                    ExpertBytes::Mmap(bank) => FillFrom::Bank {
                        bank: Arc::clone(bank),
                        offset: lid as usize * src.stride_bytes,
                    },
                    ExpertBytes::Host => {
                        FillFrom::Host(Arc::clone(pool.host.as_ref().ok_or_else(|| {
                            be(format!("moe pager: expert {id} has no host tier"))
                        })?))
                    }
                };
                fills.in_flight.insert((pool_idx, id));
                st.in_flight += 1;
                room -= 1;
                jobs.push(FillJob {
                    pool: pool_idx,
                    layer,
                    id,
                    len: src.stride_bytes,
                    from,
                });
            }
            st.cursor += 1;
        }
        if !jobs.is_empty() && !reader.post(jobs) {
            Self::fill_reader_died(fills);
        }
        Ok(())
    }

    /// Admit every expert the background reader has finished reading ([`Self::request_fills`])
    /// into a free slot of its pool ([`GpuPager::fill_staged`]): each one's copy from the reader's
    /// staging buffer into its arena slot is recorded through `rec`, between two
    /// `arena_stream_barrier`s — so it is ordered after every arena read recorded before this
    /// call, and every dispatch recorded after it, in this recording or a later one, reads the
    /// filled bytes. An expert some token routed to while it was being read is already resident
    /// and is dropped. Returns how many were admitted.
    ///
    /// A fill that cannot be admitted — its read failed, or its pool refused it — never fails the
    /// caller's forward, which needs no fill: its staging slot is released, the others are
    /// admitted, and filling is turned off for the session with one warning. A token that does
    /// route to an expert that cannot be read still fails, through the demand path.
    ///
    /// The staging slots stay held until [`Self::fills_copied`] reports `rec` complete or
    /// [`Self::forget_unsubmitted`] reports it discarded — only then may the reader write them
    /// again.
    pub fn stage_ready_fills(&mut self, rec: &crate::recorder::Recorder<'_>) -> Result<usize> {
        let Self { pools, fills, .. } = self;
        let Some(reader) = fills.reader.as_ref().filter(|_| !fills.off) else {
            return Ok(0);
        };
        // Checked before anything is taken off the queue, so an error here strands no read.
        let Some(src) = reader.buffer() else {
            return Err(be("moe pager: fill staging memory is not a device buffer"));
        };
        let Some(ready) = reader.take_ready() else {
            Self::fill_reader_died(fills);
            return Ok(0);
        };
        let (mut admitted, mut free, mut failed) = (0, Vec::new(), None);
        for r in ready {
            fills.in_flight.remove(&(r.pool, r.id));
            if let Some(l) = fills.layers.get_mut(&r.layer) {
                l.in_flight -= 1;
            }
            if let Err(e) = r.read {
                free.push(r.slot);
                failed.get_or_insert(e);
                continue;
            }
            let pager = &mut pools[r.pool].pager;
            if pager.is_resident(r.id) {
                free.push(r.slot);
                continue;
            }
            if admitted == 0 {
                rec.arena_stream_barrier();
            }
            match pager.fill_staged(rec, src, r.slot * reader.slot_bytes, r.id) {
                Ok(_) => {
                    fills.staged.push((rec.serial(), r.slot));
                    admitted += 1;
                }
                Err(e) => {
                    free.push(r.slot);
                    failed.get_or_insert(e);
                }
            }
        }
        if admitted > 0 {
            rec.arena_stream_barrier();
        }
        if !free.is_empty() && !reader.release(free) {
            Self::fill_reader_died(fills);
        }
        if let Some(e) = failed {
            Self::fills_off(fills, format_args!("a fill could not be admitted: {e}"));
        }
        Ok(admitted)
    }

    /// Every recording up to `serial` (a `Recorder::serial`) has completed or been discarded: the
    /// adapter calls this once it has waited the queue idle after submitting recording `serial`,
    /// recordings being submitted in the order they were made. The fill staging slots their
    /// copies read ([`Self::stage_ready_fills`]) are free for the reader again.
    pub fn fills_copied(&mut self, serial: u64) {
        self.release_staged_fills(|s| s <= serial);
    }

    /// Free the fill staging slots whose copies went into a recording `done` accepts — one that
    /// has completed or will never run.
    fn release_staged_fills(&mut self, done: impl Fn(u64) -> bool) {
        let fills = &mut self.fills;
        let mut free = Vec::new();
        fills.staged.retain(|&(s, slot)| {
            if done(s) {
                free.push(slot);
            }
            !done(s)
        });
        if free.is_empty() {
            return;
        }
        match &fills.reader {
            Some(r) if !fills.off => {
                if !r.release(free) {
                    Self::fill_reader_died(fills);
                }
            }
            // A dead reader's memory outlives it until no recorded copy reads it.
            _ if fills.staged.is_empty() => fills.reader = None,
            _ => {}
        }
    }

    /// The forward that just ended asked for no fill ([`Self::request_fills`]) — every layer that
    /// could fill was wholly resident, or a prefill sweep staged all its experts — so whatever the
    /// reader still holds or is reading is for experts already resident: stop it and free its
    /// memory. Called by the adapter after each forward. A later forward that finds a layer not
    /// wholly resident again (a discarded recording took fills back) starts a new reader.
    ///
    /// The reader is handed back rather than stopped here: dropping the returned value stops it,
    /// which waits for a read in progress, so the caller drops it after releasing the session's
    /// lock and no other forward waits on that read.
    pub fn end_forward(&mut self) -> StoppedFillReader {
        let fills = &mut self.fills;
        if std::mem::take(&mut fills.asked) || fills.reader.is_none() || !fills.staged.is_empty() {
            return StoppedFillReader(None);
        }
        fills.in_flight.clear();
        fills.layers.clear();
        StoppedFillReader(fills.reader.take())
    }

    /// Staging slots of the background reader that are not free: a read in progress or finished
    /// and not yet admitted, or admitted with its copy not yet known to have run. `0` once the
    /// reader is stopped, its memory freed.
    pub fn fill_slots_held(&self) -> usize {
        match &self.fills.reader {
            None => 0,
            Some(r) => r
                .queue()
                .map_or(self.fills.staged.len(), |q| r.n_slots - q.free.len()),
        }
    }

    /// Experts asked of the background reader and neither admitted nor taken back yet.
    pub fn fills_pending(&self) -> usize {
        self.fills.in_flight.len()
    }

    /// Whether the background fill reader is running ([`Self::request_fills`] starts it,
    /// [`Self::end_forward`] stops it).
    pub fn fill_reader_active(&self) -> bool {
        self.fills.reader.is_some() && !self.fills.off
    }

    /// The reader thread ended or poisoned its queue — only a panic does either:
    /// [`Self::fills_off`].
    fn fill_reader_died(fills: &mut Fills) {
        Self::fills_off(fills, "the background fill reader stopped unexpectedly");
    }

    /// Turn fills off for good, saying why once; the forwards go on reading router ids back where
    /// a layer is not wholly resident, as they would with no fills. The reader is told to read
    /// nothing more, and its memory is freed once no recorded copy reads it.
    fn fills_off(fills: &mut Fills, why: impl std::fmt::Display) {
        if !fills.off {
            tracing::warn!("[moe pager] background filling is off for this session: {why}");
        }
        fills.off = true;
        if let Some(r) = &fills.reader {
            // What it has not started is dropped; a dead reader answers `None`, with nothing to
            // take back.
            drop(r.cancel_queued());
        }
        fills.in_flight.clear();
        fills.layers.clear();
        if fills.staged.is_empty() {
            fills.reader = None;
        }
    }

    /// Experts admitted by [`Self::stage_ready_fills`] across every pool, since the session was
    /// created.
    pub fn fills(&self) -> u64 {
        self.pools.iter().map(|p| p.pager.fills()).sum()
    }

    /// Misses of every pool that were not fills: the experts tokens routed to and found absent.
    fn demand_misses(&self) -> u64 {
        self.pools
            .iter()
            .map(|p| p.pager.stats().misses)
            .sum::<u64>()
            - self.fills()
    }

    /// Freeze `buf_id`'s layer LUT window — `n_expert` slot indices starting at its `layer_base`,
    /// copied from the pool's host mirror into the tape at `*tape_cursor` — and return the tape
    /// word offset the layer's dispatches pass as `lut_base` (`lut[base + local_id]`). Must be
    /// called AFTER every `stage_role` call for that (layer, role) batch completed (the
    /// within-batch LUT rule: the window must reflect every id the batch touched). Errors on
    /// tape overflow instead of wrapping — a wrapped window could alias one an in-flight segment
    /// still reads (the cursor only resets after a full drain; see the `tape` field's doc).
    pub fn lut_window(
        &mut self,
        tape_cursor: &mut usize,
        buf_id: usize,
        n_expert: usize,
    ) -> Result<u32> {
        let (_, pool, src, _) = self
            .sources
            .get(&buf_id)
            .ok_or_else(|| be("moe pager: lut_window on an unregistered buffer"))?;
        if *tape_cursor + n_expert > self.tape_words {
            return Err(be(format!(
                "moe pager: LUT tape overflow ({} + {n_expert} > {} words) — one drain cycle \
                 recorded more layer windows than the tape holds",
                *tape_cursor, self.tape_words,
            )));
        }
        let window = self.pools[*pool]
            .pager
            .lut_words(src.layer_base as usize, n_expert);
        // The tape is session-owned Staging (persistently mapped) and the region written is
        // fresh this drain cycle — no in-flight reader can see a partial window.
        let base = as_vk_buf(self.tape.as_ref())?
            .mapped_ptr()
            .ok_or_else(|| be("pager LUT tape is not persistently mapped"))?;
        unsafe {
            std::ptr::copy_nonoverlapping(
                window.as_ptr(),
                base.add(*tape_cursor * 4).cast::<u32>(),
                n_expert,
            );
        }
        let w = *tape_cursor as u32;
        *tape_cursor += n_expert;
        Ok(w)
    }

    fn pool_of(&self, buf_id: usize) -> Result<&Pool> {
        let buf_id = self.alias_of(buf_id).unwrap_or(buf_id);
        let (_, pool, ..) = self
            .sources
            .get(&buf_id)
            .ok_or_else(|| be("moe pager: arena/lut lookup on an unregistered buffer"))?;
        Ok(&self.pools[*pool])
    }

    /// The arena buffer `buf_id`'s pool dispatches against (callers gate on [`Self::is_paged`]
    /// first — this errors on an unregistered buffer).
    pub fn arena(&self, buf_id: usize) -> Result<&dyn Buffer> {
        Ok(self.pool_of(buf_id)?.pager.arena_buffer())
    }

    /// `buf_id`'s pool arena's 64-bit `VkDeviceAddress` — the base the paged kernels scale the LUT
    /// slot index onto (`arena_addr + slot * slot_bytes`). Passed to the shader as a push constant.
    pub fn arena_addr(&self, buf_id: usize) -> Result<u64> {
        let offset = self.aliases.get(&buf_id).map_or(0, |&(_, _, off)| off as u64);
        Ok(self.pool_of(buf_id)?.pager.arena_addr() + offset)
    }

    /// `buf_id`'s pool per-slot byte stride — the multiplier the paged kernels apply to the LUT
    /// slot index (see [`Self::arena_addr`]).
    pub fn slot_bytes(&self, buf_id: usize) -> Result<usize> {
        Ok(self.pool_of(buf_id)?.slot_bytes)
    }

    /// [`Self::arena`]'s LUT twin.
    pub fn lut(&self, buf_id: usize) -> Result<&dyn Buffer> {
        Ok(self.pool_of(buf_id)?.pager.lut_buffer())
    }

    /// Aggregate stats across every pool of `role` (the pool split is a capacity detail; the
    /// hit/miss story reads per role).
    pub fn stats(&self, role: Role) -> PagerStats {
        let mut agg = PagerStats::default();
        for p in self.pools.iter().filter(|p| p.role == role) {
            let s = p.pager.stats();
            agg.hits += s.hits;
            agg.misses += s.misses;
            agg.evictions += s.evictions;
        }
        agg
    }

    /// `paging.trace`: hand every pool's buffered trace events, and its host tier's, to the trace
    /// file. Called where the stats are printed, so the trace on disk covers what the printed
    /// counters cover. Every pool is flushed even after one fails; the first failure is returned
    /// the first time only, since a failed trace stays failed and this runs after every generation.
    pub fn flush_trace(&mut self) -> Result<()> {
        let pools = self
            .pools
            .iter_mut()
            .map(|p| (&mut p.pager, p.host.as_ref()));
        flush_traces(pools, &mut self.trace_failure_reported)
    }

    /// `paging.stats` (`INFR_PAGER_STATS=1`): print each pool's hit/miss/eviction counters. Called
    /// after generation finishes (see the CLI's bench/run/serve exit paths) — cheap enough to
    /// always compute, only printed when asked.
    pub fn print_stats_if_enabled(&self) {
        if !self.print_stats {
            return;
        }
        {
            use std::sync::atomic::Ordering::Relaxed;
            let ms = |i: usize| DIAG_NS[i].load(Relaxed) as f64 / 1e6;
            let read_ms: f64 = self
                .pools
                .iter()
                .filter_map(|p| p.host.as_ref())
                .map(|h| h.stats().read_ns as f64 / 1e6)
                .sum();
            // Read-ahead (see `Prefetch`): blocks asked for / used by a miss / read and dropped
            // unused, the `_pred` ones being predictions from earlier tokens' routing.
            // `disk_read_ms` includes the background reads, which overlap each other.
            let prefetch = match self.prefetch_stats() {
                None => "prefetch=off".to_string(),
                Some((s, held)) => format!(
                    "prefetch_mb={} pf_requested={} pf_requested_pred={} pf_used={} \
                     pf_used_pred={} pf_wasted={} pf_failed={} pf_refused={} pf_stolen={} \
                     pf_waits={} pf_waited_ms={:.0} pf_held_mb={:.0}",
                    self.prefetch.as_ref().map_or(0, |p| p.budget >> 20),
                    s.requested,
                    s.requested_predicted,
                    s.used,
                    s.used_predicted,
                    s.wasted,
                    s.failed,
                    s.refused,
                    s.stolen,
                    s.waits,
                    s.waited_ns as f64 / 1e6,
                    held as f64 / (1u64 << 20) as f64,
                ),
            };
            tracing::info!(
                "[moe diag] exec_ms={:.0} n_exec={} drain_ms={:.0} n_drain={} stage_ms={:.0} final_wait_ms={:.0} disk_read_ms={:.0} {prefetch}",
                ms(0),
                DIAG_N[0].load(Relaxed),
                ms(1),
                DIAG_N[1].load(Relaxed),
                ms(2),
                ms(3),
                read_ms,
            );
        }
        for p in &self.pools {
            let s = p.pager.stats();
            tracing::info!(
                "[moe pager] {}/{:.1}MB: {} fills={} slots={}",
                p.role.name(),
                p.slot_bytes as f64 / 1e6,
                stats_suffix(&s),
                p.pager.fills(),
                p.pager.n_slots(),
            );
            // The tier below, when there is one. Its READS are the line that matters: an arena miss
            // this absorbed never touched the disk, and nothing else here tells those two apart.
            if let Some(h) = &p.host {
                let hs = h.stats();
                tracing::info!(
                    "[moe pager]   host/{}: {} slots={} reads={} {:.2}GB from disk",
                    p.role.name(),
                    stats_suffix(&hs.pager),
                    h.n_slots(),
                    hs.reads,
                    hs.bytes_read as f64 / 1e9,
                );
            }
        }
    }

    /// Per-pool `(role, VRAM residency, host tier)` counters, in pool order — the MoE twin of
    /// [`DensePagerSession::pool_stats`], and for the same reason: a tier transition that never
    /// runs is indistinguishable from one that works without these.
    pub fn pool_stats(
        &self,
    ) -> Vec<(
        Role,
        PagerStats,
        Option<infr_core::hostpager::HostPagerStats>,
    )> {
        self.pools
            .iter()
            .map(|p| (p.role, p.pager.stats(), p.host.as_ref().map(|h| h.stats())))
            .collect()
    }
}

/// `VulkanBackend::moe_pager`'s field type — a `Mutex` since `stage_role` mutates the LRU/arena and
/// the adapter calls it from `execute_static` (`&VulkanBackend`, not `&mut`).
pub type MoePagerCell = Mutex<Option<MoePagerSession>>;

// ─── Dense layer-streaming session ─────────────────────────────────────────────────────────────
//
// The MoE session above is demand-driven (routing is GPU-decided, residency resolves per touch);
// dense streaming is the SCHEDULE-driven policy `infr_core::pager`'s module doc names: a dense
// forward visits layers in one fixed order every pass, so the host knows every "miss" in advance
// and needs NO readbacks, NO LUT hop and NO paged kernel twins at all. One block = one per-layer
// weight tensor GROUP exactly as the seam uploads it (a fused qkv or gate_up concat is one
// block; split tensors are one block each) — every dense kernel already reads its weight from a
// `w_off` ELEMENT offset (the stacked-MoE-tensor convention), so a streamed dispatch computes the
// resident slot's base BYTE address (`arena_addr + slot * slot_bytes`, 64-bit — see
// `GpuPager::arena_addr`/`DensePagerSession::stage`) and rides the op's own `w_off` on top as a
// within-slot element offset, exactly like the resident path's binding + offset.
// Pools are keyed per (dtype, padded byte stride) tensor class — same reasoning as the MoE
// per-(role, slot_bytes) pools (fixed slot offsets require uniform strides; mixed-precision GGUFs
// bump a subset of layers' tensors to a wider format).
//
// Rejected alternatives (design notes for the seam this replaces):
//   - Descriptor-level (buffer, offset) rebinding: `Recorder::bind_descriptors` binds
//     `(buffer, 0, WHOLE_SIZE)` through ~seventy dispatch helpers — threading a per-binding
//     offset through every signature is a much bigger, riskier diff than reusing the `w_off`
//     element offset the kernels already take, and buys nothing (same descriptor write count).
//   - `-DPAGED` LUT twins of the dense kernels (the MoE route): pointless indirection — the host
//     knows the slot at record time, so the offset can be baked directly; a LUT hop would add a
//     device dependency for information the host already has.
//   - Embeddings / lm_head / norms / biases stay RESIDENT: norms and biases are consumed by ops
//     with no weight-offset support and are tiny (a few KB/layer); token_embd/lm_head are read at
//     every token edge — streaming lm_head would add its full bytes to every token's PCIe bill
//     with zero locality to exploit, a strict loss.

/// The tier a streamed dense block's bytes come from when VRAM misses.
pub enum DenseBytes {
    /// One or more consecutive zero-copy views into the GGUF mmap, in upload order — a fused
    /// qkv/gate_up block lists its component tensors so the concat never materializes in host RAM.
    /// The fits-in-host-RAM fast path, and what every model took before the host tier existed.
    Mmap(Vec<Arc<dyn AsRef<[u8]> + Send + Sync>>),
    /// The pool's host DRAM tier ([`DensePoolSpec::host`]), under this block's own `block_id` —
    /// the model does not fit host RAM either, so its bytes are read from the model file into a
    /// bounded arena instead of being left to the OS page cache.
    Host,
}

/// Where one streamed dense block's bytes live ([`DenseBytes`]), plus the block's schedule id
/// within its pool (ascending layer order — the cyclic-sweep key
/// `infr_core::pager::Pager::schedule` expects). The id keys BOTH tiers: a pool's host pager holds
/// exactly the same block set under the same ids, so one number locates a block in either.
pub struct DenseSource {
    pub bytes: DenseBytes,
    pub block_id: u32,
}

/// A dense streaming session's counters summed over its pools
/// ([`crate::VulkanBackend::dense_pager_totals`]).
#[derive(Clone, Copy, Debug, Default)]
pub struct DenseTotals {
    /// The VRAM arenas' residency counters.
    pub vram: PagerStats,
    /// Blocks the host tiers read off the model file; 0 without a host tier.
    pub file_reads: u64,
    /// Weight groups registered to stream.
    pub groups: usize,
}

/// One dense pool's fixed layout: every block in it is `dtype` and shares `slot_bytes` (the PADDED
/// stride, [`crate::linear::dense_stream_slot_stride`]: whole quant blocks at the dtype's slot
/// alignment, so every slot base is block- and kernel-aligned). The arena is a `bufferDeviceAddress` buffer read by 64-bit
/// pointer (see [`DensePagerSession`]), so `n_slots` is bounded only by the VRAM budget share (and
/// the seam's floor) — there is NO per-arena `maxStorageBufferRange` cap and NO u32 element-reach
/// cap (a slot's base byte address is computed in 64-bit; the op's `w_off` element offset rides on
/// top within the kernel). Contrast the resident/SSBO path, which those two caps DID bind.
pub struct DensePoolSpec {
    /// The weight dtype every block in the pool holds.
    pub dtype: infr_core::DType,
    pub slot_bytes: usize,
    pub n_slots: usize,
    pub n_blocks: usize,
    /// This pool's tier BELOW VRAM, or `None` to read every miss from the mmap (the fast path).
    ///
    /// One host pager per pool rather than one per model: a pool is already exactly a block-size
    /// class, which is the uniform-slot shape [`HostPager`] needs, so the two tiers agree on both
    /// the block set and its ids with no mapping table between them.
    pub host: Option<Arc<HostPager>>,
}

struct DensePool {
    spec: DensePoolSpec,
    pager: GpuPager,
}

impl DensePool {
    /// Slot `slot`'s base BYTE address: arena base + `slot * slot_bytes`, in 64-bit (the BDA
    /// arena's `arena_addr()`; the streamed kernel dereferences this pointer). No cap: the multiply
    /// and the address are 64-bit, so an arena of any size the VRAM budget allows is addressable.
    fn slot_addr(&self, slot: u32) -> u64 {
        self.pager.arena_addr() + slot as u64 * self.spec.slot_bytes as u64
    }
}

/// Layout for [`DensePagerSession::new`] — like [`MoePagerLayout`], sized up front so the session
/// exists (and `Backend::dense_paged` answers truthy) BEFORE the seam's weight-load closure binds
/// the first placeholder.
pub struct DensePagerLayout {
    pub pools: Vec<DensePoolSpec>,
    /// Pinned upload ring total bytes (two fence-rotated halves); `0` = [`ring_bytes`]'s
    /// floor. Each half is floored at the largest pool slot so one miss always fits.
    pub ring_bytes: usize,
}

/// One model's whole dense layer-streaming session: per-(dtype, stride) arena pools + the shared
/// pinned upload ring. Same ownership story as [`MoePagerSession`] (lives on the `VulkanBackend`
/// handle, `None` for every non-streamed model — zero cost on the resident path). A model is
/// either MoE-paged or dense-streamed, never both (the seam errors on the mixed case).
pub struct DensePagerSession {
    pools: Vec<DensePool>,
    /// `buffer_identity(placeholder)` -> (pool index, source) for every streamed block. A
    /// resident tensor's buffer is never registered here — the adapter's lookup misses and the
    /// op lowers through the ordinary resident path.
    sources: HashMap<usize, (usize, DenseSource)>,
    ring: Box<dyn Buffer>,
    ring_half_bytes: usize,
    print_stats: bool,
    /// Whether a `paging.trace` write failure was already reported (see [`flush_traces`]).
    trace_failure_reported: bool,
    /// Epoch moves forced by [`Self::force_epoch_move`], added into [`Self::placement_epoch`].
    forced_epoch_moves: u64,
}

impl DensePagerSession {
    /// [`GpuPager::forget_unsubmitted`] over every pool: recording `serial` is being discarded.
    pub fn forget_unsubmitted(&mut self, serial: u64) {
        for p in &mut self.pools {
            p.pager.forget_unsubmitted(serial);
        }
    }

    pub fn new(vk: &VulkanBackend, layout: DensePagerLayout) -> Result<Self> {
        // The streamed kernels read the arena by 64-bit device address (native_weight_addr.glsl), so
        // BDA is required. It is probed and hard-errored globally at init (lib.rs, `caps()
        // .buffer_device_address`); assert here so a future refactor that lands a dense session on a
        // BDA-less device fails loudly rather than allocating an un-addressable arena.
        debug_assert!(
            vk.caps().buffer_device_address,
            "dense streaming needs bufferDeviceAddress (BDA arena)"
        );
        let mut pools = Vec::with_capacity(layout.pools.len());
        let mut max_slot = 4usize;
        let trace = TraceFile::for_config(vk.cfg().paging.trace.as_deref())?;
        for (i, spec) in layout.pools.into_iter().enumerate() {
            max_slot = max_slot.max(spec.slot_bytes);
            // A slot sits at the arena base plus a multiple of `slot_bytes`, so it is aligned for
            // the pool's kernels exactly when the stride and the base both are.
            let align = crate::linear::dense_stream_slot_align(spec.dtype);
            if crate::linear::dense_stream_slot_stride(spec.dtype, spec.slot_bytes)
                != spec.slot_bytes
            {
                return Err(be(format!(
                    "dense pool {i}: a {:?} slot stride of {} bytes is not whole blocks at {align}-                     byte alignment",
                    spec.dtype, spec.slot_bytes
                )));
            }
            // Dense-streaming pool: the arena is a `bufferDeviceAddress` buffer the streamed
            // kernels read through a 64-bit pointer, so it may span as much VRAM as the budget
            // allows — no `maxStorageBufferRange` cap (the pre-BDA ~4 GiB-per-pool ceiling this
            // lifts), no u32 element-reach cap.
            let mut pager = GpuPager::new(vk, spec.n_blocks, spec.n_slots, spec.slot_bytes)?;
            if !pager.arena_addr().is_multiple_of(align as u64) {
                return Err(be(format!(
                    "dense pool {i}: arena address {:#x} is not {align}-byte aligned for {:?}",
                    pager.arena_addr(),
                    spec.dtype
                )));
            }
            if let Some(t) = &trace {
                let label = format!("dense pool{i}/{}B", spec.slot_bytes);
                if let Some(h) = &spec.host {
                    h.trace_to(t, format!("{label} host"), spec.n_blocks)?;
                }
                pager.trace_to(
                    t,
                    PoolInfo {
                        tier: Tier::Vram,
                        label,
                        n_blocks: spec.n_blocks,
                    },
                )?;
            }
            pools.push(DensePool { pager, spec });
        }
        let ring_total = if layout.ring_bytes > 0 {
            layout.ring_bytes
        } else {
            ring_bytes(0, vk.cfg().paging.ring)
        };
        // Each half must hold the largest slot or `stage` could never make progress on that pool.
        let ring_half_bytes = (ring_total / 2).max(max_slot);
        let ring = vk.alloc_uninit(2 * ring_half_bytes, BufferUsage::Staging)?;
        Ok(Self {
            pools,
            sources: HashMap::new(),
            ring,
            ring_half_bytes,
            print_stats: vk.cfg().paging.stats,
            trace_failure_reported: false,
            forced_epoch_moves: 0,
        })
    }

    /// The placement epoch: it moves whenever any pool places a block in a slot or takes one out
    /// ([`GpuPager::placements`], summed over the pools), and on [`Self::force_epoch_move`]. A
    /// recording that bakes slot addresses ([`Self::resident_addr`]) is valid exactly while this
    /// reads what it read when the addresses were taken.
    pub fn placement_epoch(&self) -> u64 {
        self.pools.iter().map(|p| p.pager.placements()).sum::<u64>() + self.forced_epoch_moves
    }

    /// Move [`Self::placement_epoch`] without changing any placement — a test's way to make a
    /// recording that baked slot addresses stale while every block stays where it was.
    pub fn force_epoch_move(&mut self) {
        self.forced_epoch_moves += 1;
    }

    /// The arena BYTE address `buf_id`'s block is resident at, or `None` when it is not resident.
    /// No mutation: no recency, no counters, no trace (contrast [`Self::stage`]). An error for a
    /// buffer that is not a registered streamed block.
    pub fn resident_addr(&self, buf_id: usize) -> Result<Option<u64>> {
        let (pool_idx, src) = self
            .sources
            .get(&buf_id)
            .ok_or_else(|| be("dense pager: address of an unregistered buffer"))?;
        let pool = &self.pools[*pool_idx];
        Ok(pool
            .pager
            .resident_slot(src.block_id)
            .map(|slot| pool.slot_addr(slot)))
    }

    /// Register one streamed block — called from the seam's weight-load closure (once per
    /// streamed weight group) instead of uploading it. `pool` indexes [`DensePagerLayout::pools`]
    /// (the seam enumerates the layout and the registrations from the same plan, so a mismatch is
    /// a seam bug — validated loudly here).
    pub fn register(&mut self, pool: usize, buf_id: usize, source: DenseSource) -> Result<()> {
        let p = self
            .pools
            .get(pool)
            .ok_or_else(|| be(format!("dense pager: pool index {pool} out of range")))?;
        let total: usize = match &source.bytes {
            DenseBytes::Mmap(segments) => segments.iter().map(|s| expert_bytes(s).len()).sum(),
            // Asking the host tier for the size doubles as the check that the seam registered the
            // block there first — a `Host` source whose block is unknown below would otherwise
            // fail only later, mid-generation, on the first miss.
            DenseBytes::Host => {
                let host = p.spec.host.as_ref().ok_or_else(|| {
                    be(format!(
                        "dense pager: pool {pool} has no host tier for host-backed block {}",
                        source.block_id
                    ))
                })?;
                host.block_bytes(source.block_id).ok_or_else(|| {
                    be(format!(
                        "dense pager: block {} is not registered with pool {pool}'s host tier",
                        source.block_id
                    ))
                })?
            }
        };
        if total > p.spec.slot_bytes {
            return Err(be(format!(
                "dense pager: block bytes ({total}) exceed pool {pool}'s slot stride ({})",
                p.spec.slot_bytes
            )));
        }
        if source.block_id as usize >= p.spec.n_blocks {
            return Err(be(format!(
                "dense pager: block id {} out of range for pool {pool} ({} blocks)",
                source.block_id, p.spec.n_blocks
            )));
        }
        self.sources.insert(buf_id, (pool, source));
        Ok(())
    }

    /// Whether `buf_id` (see [`buffer_identity`]) is a registered streamed block — the adapter's
    /// per-`Op::Linear` dispatch check.
    pub fn is_streamed(&self, buf_id: usize) -> bool {
        self.sources.contains_key(&buf_id)
    }

    /// Whether every pool has a slot for each of its blocks, so nothing is ever evicted: the
    /// residency pager hands out a free slot before it picks a victim
    /// (`infr_core::pager::Pager`'s `take_slot`), and a placement that is taken back (a failed
    /// fill, a discarded recording) returns its slot to the free list. Each block is then staged
    /// once and hit on every later pass.
    pub fn holds_every_block(&self) -> bool {
        self.pools
            .iter()
            .all(|p| p.pager.n_slots() >= p.spec.n_blocks)
    }

    /// How many weight groups are registered to stream.
    pub fn n_streamed(&self) -> usize {
        self.sources.len()
    }

    /// Ensure `buf_id`'s block is resident, staging a miss through `rec`-recorded ring→arena
    /// copies at `half_base + *cursor`. Returns the resident slot's arena base BYTE address (the
    /// streamed dispatch sets `w_addr` to it and adds the op's own `w_off` element offset on top —
    /// see native_weight_addr.glsl and [`crate::recorder::Recorder::linear_native_at`]), or
    /// `None` when the current ring half can't hold the miss — the caller rotates the ring
    /// (pipelined submit) and re-calls. The address is computed in 64-bit, so no arena size
    /// overflows it (the u32 element-reach the SSBO path needed is gone). Residency rides the exact
    /// cyclic-sweep policy (`infr_core::pager::Pager::schedule`); one block = one touch batch (the
    /// epoch guard protects it across the caller's rotations).
    ///
    /// # Ordering the arena
    ///
    /// A slot is written only by the ring→arena copies this records (`TRANSFER_WRITE`) and read
    /// only by streamed dispatches through a 64-bit pointer (`SHADER_READ`), which the recorder's
    /// buffer hazard tracker cannot see. So a COPY is bracketed by two
    /// [`crate::recorder::Recorder::arena_stream_barrier`]s, and a hit records none:
    ///
    /// - A pipeline barrier orders every command before it in submission order against every
    ///   command after it, across command buffers and submits on the backend's one queue. Arena
    ///   commands reach the queue in two ways. A static forward (`adapter::execute_static`, and
    ///   `adapter::stage_for_replay`, which records only copies) submits each segment before
    ///   opening the next and ends with a blocking submit, so its recording order is its
    ///   submission order. A decode replay (`adapter::current_replay`) records no copy, only
    ///   reads, and is covered by the last item below. Other submits reach the same queue in
    ///   between (scratch zero-fills, uploads, the positions readback fallback) but none of them
    ///   reads or writes a dense arena; nothing outside this fn writes one. Two forwards never
    ///   interleave their recordings, and that is the caller's to guarantee: the backend does not
    ///   serialise executes itself, so a session does it by `&mut`, and `serve --parallel` by its
    ///   step baton (`RequestCtx::gate_pass`), held across each whole execute (a prefill chunk, a
    ///   decode step or a chained chunk). This session's mutex is no substitute: a static forward
    ///   holds it only for one `stage` call, so another thread could see a block placed whose copy
    ///   is recorded but not yet submitted. A replay holds it from its epoch check to its
    ///   completion (last item), which keeps `stage` calls out of that window but cannot make an
    ///   unsubmitted copy visible.
    /// - RAW: the barrier after a copy is recorded into the same recorder before this returns, and
    ///   segments are cut only between ops, so no cut can fall between a copy and its barrier.
    ///   Every dispatch that reads the slot's current bytes is recorded after that barrier: the
    ///   op this call stages for, the other Linears of a fused block that hit it later, any later
    ///   forward, whether an early-submit cut, a ring rotation or a blocking submit separates them.
    ///   A hit therefore needs no barrier of its own; its block's last write already has one.
    /// - WAR: a miss may overwrite a slot that dispatches recorded earlier still read (an evicted
    ///   block's, possibly in an earlier segment still executing). The barrier before the copy
    ///   orders all of them before it. A hit writes nothing, so it has no WAR to order.
    /// - WAW: a second copy into a slot is after the first copy's own trailing barrier.
    /// - A copy in a recording that is discarded never runs; [`Self::forget_unsubmitted`] takes its
    ///   placement back, so no later hit relies on it.
    /// - A replayed decode recording is made only for a session that holds every block, and bakes
    ///   the slot addresses [`Self::resident_addr`] gave it together with the
    ///   [`Self::placement_epoch`] they were read at. RAW: each block it reads was resident when
    ///   it was recorded, so that block's copy and its trailing barrier went into a static forward
    ///   or the staging pass, and that forward had ended with its blocking submit before the
    ///   recording was made (executes are serialised, above, and a copy whose recording was
    ///   discarded or failed to submit is taken back, which moves the epoch). The barrier is
    ///   therefore earlier in submission order than every replay, and its second scope
    ///   (`COMPUTE_SHADER`, `SHADER_READ`) covers the replay's pointer reads, so a replay needs
    ///   no barrier of its own for the arena: the leading global barrier a GPU-position recording
    ///   opens with is not what orders it, and a recording made with `INFR_NO_GPU_POS`, which has
    ///   none, is ordered the same way. WAR: holding every block, a miss copies only into a free
    ///   slot, and a slot a recording reads is not free while its block stays placed. A block
    ///   leaves its slot only through a placement change ([`Self::forget_unsubmitted`] or a
    ///   rolled-back miss), which moves the epoch. The adapter reads the epoch under this
    ///   session's lock immediately before every replay submit, re-records if it moved, and holds
    ///   the lock until the replay has completed, so no `stage` can run between the check and the
    ///   end of the replay, whichever sequence of `serve --parallel` it stages for. A replay whose
    ///   submit fails part-way first waits for the segments it did submit
    ///   (`RecordedCmd::replay`); one whose wait fails has lost the device, which runs nothing
    ///   more.
    ///
    /// The barrier is a full compute/transfer one, so recording it on a hit as well would also
    /// serialise independent dispatches the hazard tracker lets overlap, for no ordering gained.
    pub fn stage(
        &mut self,
        rec: &crate::recorder::Recorder<'_>,
        half_base: usize,
        cursor: &mut usize,
        buf_id: usize,
    ) -> Result<Option<u64>> {
        let Self {
            pools,
            sources,
            ring,
            ring_half_bytes,
            ..
        } = self;
        let (pool_idx, src) = sources
            .get(&buf_id)
            .ok_or_else(|| be("dense pager: stage on an unregistered buffer"))?;
        let pool = &mut pools[*pool_idx];
        let id = src.block_id;
        let hit = pool.pager.is_resident(id);
        if !hit && *cursor + pool.spec.slot_bytes > *ring_half_bytes {
            return Ok(None); // half full — caller rotates and re-calls
        }
        pool.pager.begin_batch();
        if !hit {
            // WAR: every arena read recorded so far before this miss's copy (see the fn doc).
            rec.arena_stream_barrier();
        }
        // Pass the source through by reference — `schedule_staged` derefs mmap segments via
        // `expert_bytes` and pins a host block in place, so neither tier materializes a copy here.
        let (slot, consumed) = pool.pager.schedule_staged(
            rec,
            ring.as_ref(),
            half_base + *cursor,
            id,
            &src.bytes,
            pool.spec.host.as_deref(),
        )?;
        *cursor += consumed;
        if consumed > 0 {
            // RAW: the copy before every later dispatch that reads the slot (see the fn doc).
            rec.arena_stream_barrier();
        }
        Ok(Some(pool.slot_addr(slot)))
    }

    pub fn ring_half_bytes(&self) -> usize {
        self.ring_half_bytes
    }

    /// Per-pool `(VRAM residency, host tier)` counters, in pool order. Replayed decode steps are
    /// not in them (see [`Self::print_stats_if_enabled`]).
    ///
    /// The host half is what separates a VRAM miss the DRAM tier absorbed from one that reached the
    /// disk — the two are indistinguishable in every other number this session reports, and a
    /// three-tier path where one of those cases never runs looks exactly like one where it works.
    pub fn pool_stats(&self) -> Vec<(PagerStats, Option<infr_core::hostpager::HostPagerStats>)> {
        self.pools
            .iter()
            .map(|p| (p.pager.stats(), p.spec.host.as_ref().map(|h| h.stats())))
            .collect()
    }

    /// [`MoePagerSession::flush_trace`]'s dense twin.
    pub fn flush_trace(&mut self) -> Result<()> {
        let pools = self
            .pools
            .iter_mut()
            .map(|p| (&mut p.pager, p.spec.host.as_ref()));
        flush_traces(pools, &mut self.trace_failure_reported)
    }

    /// `paging.stats` (`INFR_PAGER_STATS=1`): per-pool hit/miss/eviction counters (cyclic-sweep
    /// hit rate = `(n_slots-1) / n_blocks` per pass at steady state — the honest expectation to
    /// check against).
    ///
    /// The counters count [`Self::stage`] calls, so they cover static forwards (prefill, and every
    /// decode step of a session that cannot hold every block) and the staging pass before a decode
    /// recording. A replayed decode step makes no `stage` call and counts nothing: on a session
    /// that holds every block, decode adds no hits once it replays.
    pub fn print_stats_if_enabled(&self) {
        if !self.print_stats {
            return;
        }
        for (i, p) in self.pools.iter().enumerate() {
            let s = p.pager.stats();
            tracing::info!(
                "[dense pager] pool{i}/{:.1}MB: {} slots={}/{}",
                p.spec.slot_bytes as f64 / 1e6,
                stats_suffix(&s),
                p.spec.n_slots,
                p.spec.n_blocks,
            );
            // The tier below, when there is one. Its READS are the line that matters: a VRAM miss
            // that the host tier also missed is what actually touched the disk, and nothing else
            // reported here distinguishes those two from each other.
            if let Some(h) = &p.spec.host {
                let hs = h.stats();
                tracing::info!(
                    "[dense pager]   host{i}: {} slots={} reads={} ({} streamed past the arena) \
                     {:.2}GB from disk",
                    stats_suffix(&hs.pager),
                    h.n_slots(),
                    hs.reads,
                    hs.streamed,
                    hs.bytes_read as f64 / 1e9,
                );
            }
        }
    }
}

/// `VulkanBackend::dense_pager`'s field type — same locking story as [`MoePagerCell`].
pub type DensePagerCell = Mutex<Option<DensePagerSession>>;

#[cfg(test)]
mod tests {
    use super::*;

    /// A recording discarded after it staged a layer's last missing expert takes that placement
    /// back (`forget_unsubmitted`), and with it the layer's "wholly resident": the decode fast path
    /// must not record against a window naming a slot whose copy never ran. (The other ways an
    /// expert leaves are tested on the public surface, in `tests/moe_tier_parity.rs`; this one
    /// needs the recording's serial.)
    #[test]
    #[ignore = "requires a Vulkan GPU"]
    fn a_discarded_recording_unmarks_a_resident_layer() {
        let Some(be) = infr_testkit::gpu_or_skip_noted(VulkanBackend::new()) else {
            return; // no GPU — self-skip
        };
        let (stride, n_expert, buf_id) = (256usize, 4usize, 1usize);
        let mut sess = MoePagerSession::new(
            &be,
            MoePagerLayout {
                n_blocks: n_expert,
                pools: vec![MoePoolSpec {
                    role: Role::Gate,
                    slot_bytes: stride,
                    n_slots: n_expert,
                    host: None,
                }],
                // A half holds every expert, so no staging call has to rotate.
                ring_bytes: 2 * n_expert * stride,
            },
        )
        .unwrap();
        let bank: Vec<u8> = (0..n_expert * stride).map(|i| i as u8).collect();
        sess.register(
            Role::Gate,
            buf_id,
            ExpertSource {
                bytes: ExpertBytes::Mmap(Arc::new(bank)),
                stride_bytes: stride,
                layer_base: 0,
            },
            n_expert,
        )
        .unwrap();
        let stage = |sess: &mut MoePagerSession, rec: &crate::recorder::Recorder<'_>, ids| {
            sess.begin_batch(buf_id).unwrap();
            let mut cursor = 0;
            assert_eq!(
                sess.stage_role(rec, 0, &mut cursor, buf_id, ids, false)
                    .unwrap(),
                ids.len()
            );
        };
        let rec = be.recorder().unwrap();
        stage(&mut sess, &rec, &[0, 1, 2]);
        rec.finish().unwrap();
        assert!(!sess.all_resident(buf_id, n_expert));
        let rec = be.recorder().unwrap();
        stage(&mut sess, &rec, &[3]);
        assert!(sess.all_resident(buf_id, n_expert));
        sess.forget_unsubmitted(rec.serial());
        rec.discard().unwrap();
        assert!(
            !sess.all_resident(buf_id, n_expert),
            "a discarded recording's placement left the layer resident"
        );
        assert!(sess.touch_all_hits(buf_id, n_expert).is_err());
        // The submitted placements survive.
        let rec = be.recorder().unwrap();
        stage(&mut sess, &rec, &[3]);
        rec.finish().unwrap();
        assert!(sess.all_resident(buf_id, n_expert));
        assert_eq!(sess.stats(Role::Gate).misses, 5, "0, 1, 2, then 3 twice");
    }

    /// Every placement change moves the dense placement epoch, and a hit does not: a miss into a
    /// free slot, a miss that evicts, a miss whose bytes fail (rolled back, its victim staying
    /// evicted) and a placement taken back from a discarded recording. A decode replay bakes slot
    /// addresses and trusts them exactly while the epoch stands still, so each of these is a case
    /// where a stale recording would read the wrong bytes.
    #[test]
    #[ignore = "requires a Vulkan GPU"]
    fn every_placement_change_moves_the_dense_epoch() {
        use infr_core::blockio::{BlockDesc, BlockExtent, BlockIo};
        let Some(be) = infr_testkit::gpu_or_skip_noted(VulkanBackend::new()) else {
            return; // no GPU — self-skip
        };
        /// The tier below: every block's bytes are produced except the one it names.
        struct FailOn(BlockId);
        impl BlockIo for FailOn {
            fn read_block(&self, desc: &BlockDesc, dst: &mut [u8]) -> Result<()> {
                if desc.id == self.0 {
                    return Err(infr_core::error::Error::backend(format!(
                        "injected read failure on block {}",
                        desc.id
                    )));
                }
                dst[..desc.nbytes()].fill(desc.id as u8 + 1);
                Ok(())
            }
        }
        let stride = crate::linear::dense_stream_slot_stride(infr_core::DType::F32, 4096);
        // Pool 0 holds its three blocks; pool 1 has two slots for four, read through a host tier
        // that fails block 3.
        let host = Arc::new(HostPager::new(4, stride, Arc::new(FailOn(3))).unwrap());
        for id in 0..4 {
            host.register(BlockDesc {
                id,
                extents: vec![BlockExtent {
                    offset: id as u64 * stride as u64,
                    len: stride,
                }],
            })
            .unwrap();
        }
        let spec = |n_slots, n_blocks, host| DensePoolSpec {
            dtype: infr_core::DType::F32,
            slot_bytes: stride,
            n_slots,
            n_blocks,
            host,
        };
        let mut sess = DensePagerSession::new(
            &be,
            DensePagerLayout {
                pools: vec![spec(3, 3, None), spec(2, 4, Some(host))],
                ring_bytes: 4 * stride,
            },
        )
        .unwrap();
        // Buffer identities are opaque keys to the session; small integers will do.
        let held = |b: usize| 100 + b;
        let evicting = |b: usize| 200 + b;
        for b in 0..3u32 {
            let bytes = DenseBytes::Mmap(vec![
                Arc::new(vec![b as u8; stride]) as Arc<dyn AsRef<[u8]> + Send + Sync>
            ]);
            let source = DenseSource { bytes, block_id: b };
            sess.register(0, held(b as usize), source).unwrap();
        }
        for b in 0..4u32 {
            let source = DenseSource {
                bytes: DenseBytes::Host,
                block_id: b,
            };
            sess.register(1, evicting(b as usize), source).unwrap();
        }
        // Stage `buf_id` in a recording of its own and submit it.
        let stage = |sess: &mut DensePagerSession, buf_id: usize| {
            let rec = be.recorder().unwrap();
            let mut cursor = 0;
            let staged = sess.stage(&rec, 0, &mut cursor, buf_id);
            rec.finish().unwrap();
            staged.map(|addr| addr.expect("a ring half holds one slot"))
        };

        let e = sess.placement_epoch();
        stage(&mut sess, held(0)).unwrap();
        let after_miss = sess.placement_epoch();
        assert_ne!(
            after_miss, e,
            "a miss into a free slot did not move the epoch"
        );
        stage(&mut sess, held(0)).unwrap();
        assert_eq!(sess.placement_epoch(), after_miss, "a hit moved the epoch");

        // A placement whose recording is discarded is taken back.
        let rec = be.recorder().unwrap();
        let mut cursor = 0;
        sess.stage(&rec, 0, &mut cursor, held(1)).unwrap();
        let before_forget = sess.placement_epoch();
        sess.forget_unsubmitted(rec.serial());
        rec.discard().unwrap();
        assert_ne!(
            sess.placement_epoch(),
            before_forget,
            "taking back an unsubmitted placement did not move the epoch"
        );

        // Pool 1 fills its two slots, then block 2 evicts one of them.
        stage(&mut sess, evicting(0)).unwrap();
        stage(&mut sess, evicting(1)).unwrap();
        let before_evict = sess.placement_epoch();
        stage(&mut sess, evicting(2)).unwrap();
        assert_eq!(sess.pool_stats()[1].0.evictions, 1, "block 2 did not evict");
        assert_ne!(
            sess.placement_epoch(),
            before_evict,
            "an evicting miss did not move the epoch"
        );
        // Block 3's bytes fail: its miss evicts a block and is rolled back, so the victim is gone
        // and nothing took its slot.
        let resident = |sess: &DensePagerSession| {
            (0..3)
                .filter(|&b| sess.resident_addr(evicting(b)).unwrap().is_some())
                .count()
        };
        assert_eq!(resident(&sess), 2);
        let before_rollback = sess.placement_epoch();
        assert!(stage(&mut sess, evicting(3)).is_err());
        assert_eq!(
            resident(&sess),
            1,
            "the failed miss did not evict its victim"
        );
        assert_eq!(sess.resident_addr(evicting(3)).unwrap(), None);
        assert_ne!(
            sess.placement_epoch(),
            before_rollback,
            "a rolled-back miss that evicted a block did not move the epoch"
        );
    }

    // ── #4: GpuPager::new dimension validation returns Err (not panic) on bad input ──────────────
    #[test]
    fn validate_pager_dims_rejects_zero_slots() {
        assert!(validate_pager_dims(0, 64).is_err());
    }

    #[test]
    fn validate_pager_dims_rejects_misaligned_slot_bytes() {
        assert!(validate_pager_dims(4, 3).is_err());
        assert!(validate_pager_dims(4, 6).is_err());
    }

    #[test]
    fn validate_pager_dims_accepts_valid() {
        assert!(validate_pager_dims(1, 4).is_ok());
        assert!(validate_pager_dims(238, 13 << 20).is_ok());
    }

    // ── #5: record_placement / apply_placement LUT bookkeeping is byte-identical to the old
    //        inline evict-then-insert blocks (unit-tested on a plain mirror, no GPU) ──────────────
    #[test]
    fn apply_placement_insert_no_eviction() {
        let mut lut = vec![NOT_RESIDENT; 8];
        apply_placement(&mut lut, 3, 5, None);
        assert_eq!(lut[3], 5);
        // every other entry untouched
        for (i, &v) in lut.iter().enumerate() {
            if i != 3 {
                assert_eq!(v, NOT_RESIDENT);
            }
        }
    }

    #[test]
    fn apply_placement_evict_then_insert() {
        let mut lut = vec![NOT_RESIDENT; 8];
        // block 2 already resident in slot 5
        apply_placement(&mut lut, 2, 5, None);
        // block 6 moves into slot 5, evicting block 2 (the old occupant of that slot)
        apply_placement(&mut lut, 6, 5, Some(2));
        assert_eq!(
            lut[2], NOT_RESIDENT,
            "evicted block must clear to NOT_RESIDENT"
        );
        assert_eq!(lut[6], 5, "new block records the reused slot index");
    }

    #[test]
    fn apply_placement_insert_evict_order_matters_for_self_reuse() {
        // If a block were (pathologically) evicting itself, the insert must win — evict clears
        // first, then insert writes. Guards the ordering the old inline blocks had.
        let mut lut = vec![NOT_RESIDENT; 4];
        apply_placement(&mut lut, 1, 7, Some(1));
        assert_eq!(lut[1], 7);
    }

    #[test]
    fn apply_placement_ignores_out_of_range_ids() {
        // Mirrors the old `get_mut(..)` guards: an id/evicted past the mirror end is a no-op, not
        // a panic (an out-of-pool layer's block is never asked for, but stay total).
        let mut lut = vec![NOT_RESIDENT; 2];
        apply_placement(&mut lut, 99, 3, Some(88));
        assert_eq!(lut, vec![NOT_RESIDENT; 2]);
    }

    /// An expert larger than the whole fill-ahead budget still gets a staging slot — one — so it
    /// is filled like any other rather than never requested.
    #[test]
    fn an_expert_larger_than_the_fill_budget_gets_one_slot() {
        assert_eq!(fill_slot_count(FILL_AHEAD_BYTES + 4), 1);
        assert_eq!(fill_slot_count(FILL_AHEAD_BYTES), 1);
        assert_eq!(fill_slot_count(FILL_AHEAD_BYTES / 4), 4);
    }

    /// Fill-reader memory with no device behind it: `n_slots` slots of `slot_bytes`, zeroed.
    fn host_fill_memory(slot_bytes: usize, n_slots: usize) -> FillMemory {
        FillMemory::Host(
            (0..slot_bytes * n_slots)
                .map(|_| std::cell::UnsafeCell::new(0))
                .collect(),
        )
    }

    /// Poll `reader` until `done` accepts what it has ready, or fail after a generous timeout.
    /// `None` from the reader (it has died) is passed to `done` too.
    fn poll_reader(reader: &FillReader, mut done: impl FnMut(Option<Vec<FillReady>>) -> bool) {
        let deadline = std::time::Instant::now() + std::time::Duration::from_secs(10);
        while !done(reader.take_ready()) {
            assert!(
                std::time::Instant::now() < deadline,
                "the fill reader never got there"
            );
            std::thread::sleep(std::time::Duration::from_millis(1));
        }
    }

    fn bank_job(bank: Arc<dyn AsRef<[u8]> + Send + Sync>, id: BlockId, offset: usize) -> FillJob {
        FillJob {
            pool: 0,
            layer: 0,
            id,
            len: 16,
            from: FillFrom::Bank { bank, offset },
        }
    }

    /// The reader puts each expert's own bytes into the staging slot it reports, and a slot is
    /// handed out again only after it is released: with one slot and two jobs, the second waits.
    #[test]
    fn the_fill_reader_reads_each_expert_into_its_slot() {
        let bank: Arc<dyn AsRef<[u8]> + Send + Sync> = Arc::new((0..64u8).collect::<Vec<u8>>());
        let reader = FillReader::spawn(host_fill_memory(16, 1), 16, 1).unwrap();
        let (base, _) = reader.memory.extent().unwrap();
        let slot_bytes = |slot: usize| {
            // SAFETY: the reader has handed this slot over (it is in `ready`) and holds no other
            // job, so nothing writes it while it is read.
            unsafe { std::slice::from_raw_parts(base.add(slot * 16), 16) }.to_vec()
        };
        assert!(reader.post(vec![bank_job(bank.clone(), 1, 16), bank_job(bank, 3, 48)]));
        let mut ready = Vec::new();
        poll_reader(&reader, |r| {
            ready.extend(r.expect("reader alive"));
            !ready.is_empty()
        });
        // The only slot is held until released, so the reader must go to sleep with the second
        // job still queued — and never get there if it took the held slot for it.
        let deadline = std::time::Instant::now() + std::time::Duration::from_secs(10);
        loop {
            let q = reader.queue().expect("reader alive");
            if q.starved {
                assert_eq!(q.jobs.len(), 1, "the second job was taken");
                assert!(q.ready.is_empty() && q.free.is_empty());
                break;
            }
            drop(q);
            assert!(
                std::time::Instant::now() < deadline,
                "the reader never waited for the held slot: a second read went into it"
            );
            std::thread::sleep(std::time::Duration::from_millis(1));
        }
        assert_eq!(ready.len(), 1);
        let first = ready.pop().unwrap();
        assert_eq!((first.id, first.slot), (1, 0));
        first.read.unwrap();
        assert_eq!(slot_bytes(0), (16..32u8).collect::<Vec<_>>());
        assert!(reader.release([first.slot]));
        let mut second = None;
        poll_reader(&reader, |r| {
            second = r.expect("reader alive").pop();
            second.is_some()
        });
        assert_eq!(second.unwrap().id, 3);
        assert_eq!(slot_bytes(0), (48..64u8).collect::<Vec<_>>());
    }

    /// A reader thread that panics is noticed: its calls answer `None`/`false` instead of an empty
    /// queue forever, which is what lets the session turn fills off rather than wait on it.
    #[test]
    fn a_dead_fill_reader_is_noticed() {
        struct Panics;
        impl AsRef<[u8]> for Panics {
            fn as_ref(&self) -> &[u8] {
                panic!("injected fill read panic")
            }
        }
        let reader = FillReader::spawn(host_fill_memory(16, 2), 16, 2).unwrap();
        assert!(reader.post(vec![bank_job(Arc::new(Panics), 0, 0)]));
        poll_reader(&reader, |r| r.is_none());
        assert!(!reader.post(vec![bank_job(Arc::new(Panics), 1, 0)]));
        assert!(!reader.release([0]));
        assert!(reader.cancel_queued().is_none());
    }

    /// Releasing a staging slot the session does not hold — here one that is already free — is a
    /// broken ownership protocol, which debug builds catch.
    #[test]
    #[cfg(debug_assertions)]
    #[should_panic(expected = "released while not held")]
    fn releasing_a_free_fill_slot_panics_in_debug() {
        let reader = FillReader::spawn(host_fill_memory(16, 2), 16, 2).unwrap();
        reader.release([1]);
    }

    /// The tier below for the read-ahead tests: block `id`'s bytes are a pattern of its id, every
    /// read is counted, a block listed in `fail_once` fails its next read, and a read of the
    /// block `hold` names waits (after raising `held`) until `hold` is cleared.
    #[derive(Default)]
    struct PatternIo {
        reads: std::sync::atomic::AtomicUsize,
        fail_once: Mutex<Vec<BlockId>>,
        fail_always: Option<BlockId>,
        /// `(block whose read waits, a read of it is waiting)`.
        hold: Mutex<(Option<BlockId>, bool)>,
        hold_changed: std::sync::Condvar,
    }

    const PATTERN_BLOCK: usize = 16;

    fn pattern(id: BlockId) -> Vec<u8> {
        (0..PATTERN_BLOCK)
            .map(|i| (id as usize * 31 + i) as u8)
            .collect()
    }

    impl infr_core::blockio::BlockIo for PatternIo {
        fn read_block(
            &self,
            desc: &infr_core::blockio::BlockDesc,
            dst: &mut [u8],
        ) -> Result<()> {
            self.reads
                .fetch_add(1, std::sync::atomic::Ordering::SeqCst);
            let mut hold = self.hold.lock().unwrap();
            while hold.0 == Some(desc.id) {
                hold.1 = true;
                self.hold_changed.notify_all();
                hold = self.hold_changed.wait(hold).unwrap();
            }
            drop(hold);
            let mut fail = self.fail_once.lock().unwrap();
            let failing = fail.iter().position(|&id| id == desc.id);
            if failing.map(|i| fail.remove(i)).is_some() || self.fail_always == Some(desc.id) {
                return Err(infr_core::error::Error::backend(format!(
                    "injected read failure on block {}",
                    desc.id
                )));
            }
            dst[..desc.nbytes()].copy_from_slice(&pattern(desc.id));
            Ok(())
        }
    }

    /// A stream-only tier over `io` with blocks `0..n` registered, as the phone's expert pools
    /// have below them.
    fn stream_tier(io: &Arc<PatternIo>, n: BlockId) -> Arc<HostPager> {
        use infr_core::blockio::{BlockDesc, BlockExtent};
        let host = HostPager::stream_only(PATTERN_BLOCK, io.clone()).unwrap();
        for id in 0..n {
            host.register(BlockDesc {
                id,
                extents: vec![BlockExtent {
                    offset: id as u64 * PATTERN_BLOCK as u64,
                    len: PATTERN_BLOCK,
                }],
            })
            .unwrap();
        }
        Arc::new(host)
    }

    fn prefetch_job(host: &Arc<HostPager>, id: BlockId) -> PrefetchJob {
        PrefetchJob {
            key: (0, id),
            host: Arc::clone(host),
            len: PATTERN_BLOCK,
        }
    }

    /// Wait until `done` holds of the read-ahead's state, or fail after a generous timeout.
    fn poll_prefetch(p: &Prefetch, done: impl Fn(&PrefetchState) -> bool) {
        let deadline = std::time::Instant::now() + std::time::Duration::from_secs(10);
        while !done(&p.shared.lock()) {
            assert!(
                std::time::Instant::now() < deadline,
                "the read-ahead never got there"
            );
            std::thread::sleep(std::time::Duration::from_millis(1));
        }
    }

    fn is_ready(st: &PrefetchState, id: BlockId) -> bool {
        matches!(
            st.entries.get(&(0, id)).map(|e| &e.slot),
            Some(PrefetchSlot::Ready(_))
        )
    }

    fn reads(io: &PatternIo) -> usize {
        io.reads.load(std::sync::atomic::Ordering::SeqCst)
    }

    /// A miss whose block was read ahead is served from memory — no second read of the tier
    /// below — with exactly the bytes the synchronous read produces, and the block then leaves
    /// the read-ahead.
    #[test]
    fn a_prefetched_block_is_used_and_equals_the_synchronous_bytes() {
        let io = Arc::new(PatternIo::default());
        let host = stream_tier(&io, 4);
        let mut p = Prefetch::new(1 << 20, 2, 1);
        p.request(vec![prefetch_job(&host, 2)], false);
        poll_prefetch(&p, |st| is_ready(st, 2));
        assert_eq!(reads(&io), 1);

        // A slot longer than the block, as a padded stride would be: only the front is written.
        let mut from_prefetch = vec![0xEEu8; PATTERN_BLOCK + 4];
        fill_stream_miss(Some(&p), &host, (0, 2), &mut from_prefetch).unwrap();
        assert_eq!(reads(&io), 1, "the miss read the block again");

        let mut synchronous = vec![0xEEu8; PATTERN_BLOCK + 4];
        host.fill(2, &mut synchronous).unwrap();
        assert_eq!(from_prefetch, synchronous);
        assert_eq!(&from_prefetch[..PATTERN_BLOCK], pattern(2).as_slice());

        let (stats, held) = p.stats();
        assert_eq!((stats.requested, stats.used, stats.wasted), (1, 1, 0));
        assert_eq!(held, 0, "a used block still counts against the budget");
        // Used once: the next miss of that block reads it.
        fill_stream_miss(Some(&p), &host, (0, 2), &mut from_prefetch).unwrap();
        assert_eq!(reads(&io), 3);
    }

    /// A background read that fails leaves nothing behind: the miss reads the block itself and
    /// gets the right bytes. A block never asked for is read the same way, and a block whose
    /// synchronous read fails too is an error, not stale or zeroed bytes.
    #[test]
    fn a_failed_or_absent_prefetch_falls_back_to_the_synchronous_read() {
        let io = Arc::new(PatternIo {
            fail_once: Mutex::new(vec![3]),
            fail_always: Some(1),
            ..PatternIo::default()
        });
        let host = stream_tier(&io, 4);
        let mut p = Prefetch::new(1 << 20, 2, 1);
        p.request(vec![prefetch_job(&host, 3), prefetch_job(&host, 1)], false);
        poll_prefetch(&p, |st| st.stats.failed == 2);
        let (stats, held) = p.stats();
        assert_eq!((stats.requested, stats.used, held), (2, 0, 0));

        let mut dst = vec![0u8; PATTERN_BLOCK];
        fill_stream_miss(Some(&p), &host, (0, 3), &mut dst).unwrap();
        assert_eq!(dst, pattern(3), "the fallback read the wrong bytes");
        // Never asked for.
        fill_stream_miss(Some(&p), &host, (0, 0), &mut dst).unwrap();
        assert_eq!(dst, pattern(0));
        // The same block of another pool is another block: nothing is taken for it.
        p.request(vec![prefetch_job(&host, 2)], false);
        poll_prefetch(&p, |st| is_ready(st, 2));
        assert!(p.take((1, 2)).is_none());
        // No read-ahead at all.
        fill_stream_miss(None, &host, (0, 2), &mut dst).unwrap();
        assert_eq!(dst, pattern(2));
        // The synchronous read's own failure is reported.
        assert!(fill_stream_miss(Some(&p), &host, (0, 1), &mut dst).is_err());
        assert_eq!(p.stats().0.used, 0);
    }

    /// A miss waits for a read in progress instead of reading the block a second time, and takes
    /// back a block no thread has started, to read it itself.
    #[test]
    fn a_miss_waits_for_a_read_in_progress_and_takes_back_a_queued_one() {
        let io = Arc::new(PatternIo::default());
        io.hold.lock().unwrap().0 = Some(0);
        let host = stream_tier(&io, 4);
        // One thread, held inside block 0's read: block 1 stays queued behind it.
        let mut p = Prefetch::new(1 << 20, 1, 1);
        p.request(vec![prefetch_job(&host, 0), prefetch_job(&host, 1)], false);
        {
            let mut hold = io.hold.lock().unwrap();
            while !hold.1 {
                hold = io.hold_changed.wait(hold).unwrap();
            }
        }
        let mut dst = vec![0u8; PATTERN_BLOCK];
        fill_stream_miss(Some(&p), &host, (0, 1), &mut dst).unwrap();
        assert_eq!(dst, pattern(1));
        assert_eq!(p.stats().0.stolen, 1);

        std::thread::scope(|s| {
            let waiter = s.spawn(|| {
                let mut dst = vec![0u8; PATTERN_BLOCK];
                fill_stream_miss(Some(&p), &host, (0, 0), &mut dst).unwrap();
                dst
            });
            // Let the miss reach its wait (if it has not, it still finds the block: `Reading`
            // until the hold is cleared, `Ready` after), then let the read finish.
            std::thread::sleep(std::time::Duration::from_millis(20));
            io.hold.lock().unwrap().0 = None;
            io.hold_changed.notify_all();
            assert_eq!(waiter.join().unwrap(), pattern(0));
        });
        let (stats, held) = p.stats();
        assert_eq!((stats.used, stats.stolen, held), (1, 1, 0));
        assert_eq!(reads(&io), 2, "block 0 or 1 was read twice");
    }

    /// The read-ahead never holds more than its budget: a request past it drops the oldest block
    /// read and not used, and is refused when nothing can be dropped.
    #[test]
    fn the_prefetch_stays_within_its_budget() {
        let io = Arc::new(PatternIo::default());
        let host = stream_tier(&io, 4);
        // One thread, so the blocks become ready in the order asked: block 0 is the oldest.
        let mut p = Prefetch::new(2 * PATTERN_BLOCK, 1, 1);
        p.request(vec![prefetch_job(&host, 0), prefetch_job(&host, 1)], true);
        poll_prefetch(&p, |st| is_ready(st, 0) && is_ready(st, 1));
        // Asked for twice: not read twice.
        p.request(vec![prefetch_job(&host, 1)], false);
        assert_eq!(p.stats().0.requested, 2);

        p.request(vec![prefetch_job(&host, 2)], false);
        poll_prefetch(&p, |st| is_ready(st, 2));
        let (stats, held) = p.stats();
        assert_eq!((stats.wasted, held), (1, 2 * PATTERN_BLOCK));
        assert!(p.take((0, 0)).is_none(), "the oldest block was kept");
        assert!(p.take((0, 1)).is_some());
        assert!(p.take((0, 2)).is_some());

        // A block larger than the whole budget is never taken on.
        let mut big = prefetch_job(&host, 3);
        big.len = 3 * PATTERN_BLOCK;
        p.request(vec![big], false);
        let (stats, held) = p.stats();
        assert_eq!((stats.refused, held), (1, 0));
    }

    /// A recording discarded after background fills were admitted into it takes them back
    /// (`forget_unsubmitted`) and frees their staging slots, which the reader needs for anything
    /// more; the layer then fills again and becomes wholly resident.
    #[test]
    #[ignore = "requires a Vulkan GPU"]
    fn a_discarded_recording_frees_its_fill_slots() {
        let Some(be) = infr_testkit::gpu_or_skip_noted(VulkanBackend::new()) else {
            return; // no GPU — self-skip
        };
        let (stride, n_expert, buf_id) = (256usize, 4usize, 1usize);
        let mut sess = MoePagerSession::new(
            &be,
            MoePagerLayout {
                n_blocks: n_expert,
                pools: vec![MoePoolSpec {
                    role: Role::Gate,
                    slot_bytes: stride,
                    n_slots: n_expert,
                    host: None,
                }],
                ring_bytes: 2 * n_expert * stride,
            },
        )
        .unwrap();
        let bank: Vec<u8> = (0..n_expert * stride).map(|i| i as u8).collect();
        sess.register(
            Role::Gate,
            buf_id,
            ExpertSource {
                bytes: ExpertBytes::Mmap(Arc::new(bank)),
                stride_bytes: stride,
                layer_base: 0,
            },
            n_expert,
        )
        .unwrap();
        sess.begin_batch(buf_id).unwrap();
        let rec = be.recorder().unwrap();
        let mut cursor = 0;
        sess.stage_role(&rec, 0, &mut cursor, buf_id, &[0], false)
            .unwrap();
        rec.finish().unwrap();
        // The first request only notes the demand count; the second asks for the rest.
        sess.request_fills(&be, &[buf_id]).unwrap();
        sess.request_fills(&be, &[buf_id]).unwrap();
        let absent = n_expert - 1;
        assert_eq!(sess.fills_pending(), absent);
        let rec = be.recorder().unwrap();
        let deadline = std::time::Instant::now() + std::time::Duration::from_secs(10);
        let mut admitted = 0;
        while admitted < absent {
            assert!(
                std::time::Instant::now() < deadline,
                "the reader never got there"
            );
            admitted += sess.stage_ready_fills(&rec).unwrap();
            std::thread::sleep(std::time::Duration::from_millis(1));
        }
        assert!(sess.all_resident(buf_id, n_expert));
        assert_eq!(sess.fill_slots_held(), absent);
        sess.forget_unsubmitted(rec.serial());
        rec.discard().unwrap();
        assert!(!sess.all_resident(buf_id, n_expert));
        assert_eq!(
            sess.fill_slots_held(),
            0,
            "a discarded recording's fills kept their staging slots"
        );
        let deadline = std::time::Instant::now() + std::time::Duration::from_secs(10);
        while !sess.all_resident(buf_id, n_expert) {
            assert!(
                std::time::Instant::now() < deadline,
                "the layer never filled again"
            );
            let rec = be.recorder().unwrap();
            sess.stage_ready_fills(&rec).unwrap();
            rec.finish().unwrap();
            sess.fills_copied(u64::MAX);
            sess.request_fills(&be, &[buf_id]).unwrap();
            std::thread::sleep(std::time::Duration::from_millis(1));
        }
        assert_eq!(sess.fill_slots_held(), 0);
    }
}
