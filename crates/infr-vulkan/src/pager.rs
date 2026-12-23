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
//! (`infr-llama`'s seam / this crate's adapter) packs a `BlockId` from `(layer, role,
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

use infr_core::backend::{Buffer, BufferUsage};
use infr_core::error::Result;
use infr_core::hostpager::HostPager;
use infr_core::pager::trace::{PoolInfo, Tier, TraceFile};
use infr_core::pager::{BlockId, Insert, Pager, PagerStats, Resolution, NOT_RESIDENT};
use infr_core::Backend;

use super::{as_vk_buf, be, VulkanBackend};

mod dense;
mod fill;
mod moe;

pub use dense::{
    DenseBytes, DensePagerCell, DensePagerLayout, DensePagerSession, DensePoolSpec, DenseSource,
    DenseTotals,
};
pub use fill::{StoppedFillReader, FILL_AHEAD_BYTES};
pub use moe::{
    ExpertBytes, ExpertSource, MoePagerCell, MoePagerLayout, MoePagerSession, MoePoolSpec, Role,
    WeightAliases,
};

use fill::*;
#[cfg(test)]
use moe::*;

/// Validate [`GpuPager::new`]'s block dimensions and return the total arena byte size. Pure (no
/// GPU) so it can be unit-tested and so a bad seam budget (0 slots), zero/misaligned stride, or
/// overflowing total size returns `Err` before any allocation.
fn validate_pager_dims(n_slots: usize, slot_bytes: usize) -> Result<usize> {
    if n_slots == 0 {
        return Err(be("GpuPager needs at least one slot"));
    }
    if slot_bytes == 0 {
        return Err(be("GpuPager slot_bytes must be non-zero"));
    }
    if !slot_bytes.is_multiple_of(4) {
        return Err(be(
            "GpuPager slot_bytes must be u32-aligned (the arena is read as u32 words)",
        ));
    }
    n_slots.checked_mul(slot_bytes).ok_or_else(|| {
        be(format!(
            "GpuPager arena size overflows usize ({n_slots} * {slot_bytes})"
        ))
    })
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
        // Both are reachable from a too-small seam VRAM budget (0 slots) or a sizing bug, i.e.
        // recoverable input — return `Err` rather than aborting the process.
        let arena_bytes = validate_pager_dims(n_slots, slot_bytes)?;
        // Pointer-addressed: no per-arena binding cap — a pool spans as much VRAM as the budget
        // allows (the alloc-time VRAM budget guard is the only backstop).
        let (arena, arena_addr) = vk.alloc_arena_bda(arena_bytes)?;
        let lut_dev = vk.alloc_uninit(n_blocks.max(1) * 4, BufferUsage::Staging)?;
        let lut_host = vec![NOT_RESIDENT; n_blocks.max(1)];
        // Seed the device LUT with the same all-absent state (arena/LUT start coherent).
        vk.upload(lut_dev.as_ref(), bytemuck::cast_slice(&lut_host))?;
        Ok(Self {
            pager: Pager::new(n_slots),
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
        fill().inspect_err(|_| {
            self.pager.evict(id);
            apply_placement(&mut self.lut_host, id, NOT_RESIDENT, evicted);
            self.lut_dirty = true;
            self.placements += 1;
        })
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
                // All-or-nothing, as in `touch_staged`: a block whose bytes cannot be produced is
                // taken back out rather than left resident over its slot's previous occupant.
                let total = self.fill_or_roll_back(id, evicted, || {
                    let ring = as_vk_buf(ring)?;
                    let fits = |n: usize| check_ring_region(ring.size, ring_off, n, slot_bytes);
                    let base = ring
                        .mapped_ptr()
                        .ok_or_else(|| be("pager staging ring is not persistently mapped"))?;
                    Ok(match bytes {
                        DenseBytes::Mmap(segments) => {
                            let total: usize = segments.iter().map(|s| expert_bytes(s).len()).sum();
                            fits(total)?;
                            let mut off = ring_off;
                            for s in segments {
                                let seg = expert_bytes(s);
                                // SAFETY: the segments add up to `total`, which `fits` placed
                                // inside the ring's mapping at `ring_off`, a region that is this
                                // call's until the recording that reads it completes (the ring
                                // contract in this function's doc, which the caller keeps).
                                unsafe { par_copy_to_mapped(seg, base.add(off)) };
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
                            fits(n)?;
                            // Delivered STRAIGHT into the ring. `HostPager::fill` copies out of
                            // its arena on a hit and reads into a free slot while one remains, but
                            // once the arena is full it reads the block into this buffer directly
                            // — one copy on the streaming majority instead of two, which is the
                            // cost `docs/perf/results.md` measured the pin-then-memcpy shape
                            // paying.
                            //
                            // SAFETY: `fits` placed `[ring_off, ring_off + n)` inside the
                            // persistently-mapped ring. It is this caller's own region, reserved
                            // by its cursor before this call and not reused until the recording
                            // that reads it completes (the fn's ring contract), which nothing
                            // here checks.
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
                // The slot's place in the arena.
                let len = self.slot_bytes;
                vk.copy_ranges(
                    staging,
                    self.arena.as_ref(),
                    &[(0, slot as usize * len, len)],
                )?;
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
///
/// # Safety
///
/// `dst` is valid for writes of `src.len()` bytes that do not overlap `src`, and nothing else
/// reads or writes them until this returns.
unsafe fn par_copy_to_mapped(src: &[u8], dst: *mut u8) {
    use rayon::prelude::*;
    const CHUNK: usize = 4 << 20;
    if src.len() <= CHUNK {
        // SAFETY: this function's contract.
        unsafe { std::ptr::copy_nonoverlapping(src.as_ptr(), dst, src.len()) };
        return;
    }
    let dst_addr = dst as usize; // Send-able; each chunk writes a disjoint range
                                 // SAFETY: this function's contract; each chunk writes its own range of `dst`.
    src.par_chunks(CHUNK).enumerate().for_each(|(i, c)| unsafe {
        std::ptr::copy_nonoverlapping(c.as_ptr(), (dst_addr + i * CHUNK) as *mut u8, c.len());
    });
}

/// Refuse a staged block of `bytes` at `ring_off` that is over its pool's slot stride, or whose
/// slot's region runs past a ring of `ring_len` bytes: the copy into the mapping is unchecked, so
/// this is its bound.
fn check_ring_region(
    ring_len: usize,
    ring_off: usize,
    bytes: usize,
    slot_bytes: usize,
) -> Result<()> {
    if bytes > slot_bytes {
        return Err(be(format!(
            "dense pager: a {bytes}-byte block exceeds the pool's slot stride ({slot_bytes})"
        )));
    }
    if ring_off
        .checked_add(slot_bytes)
        .is_none_or(|end| end > ring_len)
    {
        return Err(be(format!(
            "dense pager: the {slot_bytes}-byte slot region at {ring_off} does not fit the \
             {ring_len}-byte staging ring"
        )));
    }
    Ok(())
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
    // SAFETY: `dst` is an exclusive slice of `src.len()` bytes.
    unsafe { par_copy_to_mapped(src, dst.as_mut_ptr()) };
    Ok(())
}

use std::sync::Mutex;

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

/// Upload-ring sizing policy — pure budget arithmetic, so it lives in the shared seam
/// ([`infr_core::pager::ring_bytes`], which owns the doc and the boundary tests). Re-exported
/// under this crate's old path because the ring it sizes is a Vulkan buffer pair and every call
/// site here reads better next to them. The `paging.ring` override comes off the backend's
/// `Config` (`INFR_PAGER_RING`), so the caller passes it in.
pub use infr_core::pager::ring_bytes;

#[cfg(test)]
#[path = "pager/pager_tests.rs"]
mod tests;
