//! The DRAM tier of the weight pager: a fixed-size host arena of uniform slots, filled from a
//! [`BlockIo`] on a miss and read IN PLACE while pinned (`docs/internals/disk-streaming.md` §3.3).
//!
//! Unlike the VRAM pagers, whose callers copy a slot's bytes out and then forget it, this tier's
//! callers dereference the slot itself — a CPU kernel reads a weight for a whole op, a staging copy
//! reads one until the copy is recorded. That is what the pins in [`crate::pager`] are for, and it
//! is why the arena is raw storage rather than a `Vec` behind a lock: readers of different slots
//! must not serialize against each other or against a fill.
//!
//! # Soundness
//! One `Mutex` guards ALL residency state (the [`Pager`], the per-block `SlotState`); the arena
//! bytes are outside it, reached only through raw pointers under these rules:
//!
//! - **A slot is written only by the thread that put its block into `SlotState::Loading`**, which
//!   happens under the lock, on a miss, for a block that thread has just pinned. A pinned block
//!   cannot be evicted, so no other thread can be handed the same slot meanwhile.
//! - **A slot is read only through a [`Pin`]**, which exists only for a block that is `Ready` and
//!   pinned, **or under the lock** while its block is `Ready` ([`HostPager::read`]'s hit copy). Any
//!   thread asking for a `Loading` block waits instead of reading it.
//! - **The arena is never reallocated**, and no reference to the whole buffer is ever formed —
//!   every access is a `from_raw_parts` over one slot's own range, so a reader of slot 3 and a
//!   filler of slot 7 never hold overlapping references.
//!
//! Together those give: for any byte, at most one writer and no concurrent reader.

use crate::blockio::{BlockDesc, BlockIo};
use crate::error::{Error, Result};
use crate::pager::{BlockId, Insert, Pager, PagerStats, Resolution};
use std::collections::{HashMap, HashSet};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Condvar, Mutex, MutexGuard, PoisonError};

/// Split an arena budget across uniform size classes, in slots per class.
///
/// `classes` is `(slot_bytes, n_blocks)` per class. Each gets a share of the budget proportional to
/// its share of the pageable bytes — byte share is access share, because a forward pass reads every
/// block exactly once — floored at one slot and capped at its block count, since slots past that
/// are unusable. Classes are seated largest-total-bytes first, so when the budget runs out it is
/// the classes that matter least that go unseated (`0` slots; the caller keeps those on whatever
/// path it had before). Returns one entry per input class, in the input's order.
///
/// Pure arithmetic, and shared by both consumers of the tier: the CPU backend sizes its pools per
/// weight-size class, and the Vulkan dense session sizes one host pool under each VRAM pool. Two
/// copies of this rule would be two budgets that drift.
pub fn plan_slots(budget_bytes: usize, classes: &[(usize, usize)]) -> Vec<usize> {
    let mut out = vec![0usize; classes.len()];
    let class_bytes = |size: usize, n: usize| (size as u128).saturating_mul(n as u128);
    let total: u128 = classes.iter().fold(0u128, |acc, &(size, n)| {
        acc.saturating_add(class_bytes(size, n))
    });
    if total == 0 || budget_bytes == 0 {
        return out;
    }
    let mut order: Vec<usize> = (0..classes.len()).collect();
    // Largest total bytes first; size then index break ties, so the split is reproducible for a
    // given model and budget rather than depending on how the caller happened to enumerate.
    order.sort_unstable_by_key(|&i| {
        let (size, n) = classes[i];
        (
            std::cmp::Reverse(class_bytes(size, n)),
            std::cmp::Reverse(size),
            i,
        )
    });
    let mut left = budget_bytes;
    for i in order {
        let (slot_bytes, n_blocks) = classes[i];
        if slot_bytes == 0 || n_blocks == 0 {
            continue;
        }
        let bytes = class_bytes(slot_bytes, n_blocks);
        let share_u128 = (budget_bytes as u128).checked_mul(bytes).map_or_else(
            || {
                // `budget_bytes` fits in 64 bits and `total >= bytes >= 2^64` whenever the
                // product overflows `u128`, so scaling both by 2^64 keeps the ratio finite and
                // non-overflowing.
                let denom = (total >> 64).max(1);
                (budget_bytes as u128).saturating_mul(bytes >> 64) / denom
            },
            |prod| prod / total,
        );
        let share = share_u128.min(usize::MAX as u128) as usize;
        let want = (share / slot_bytes).clamp(1, n_blocks);
        let n_slots = want.min(left / slot_bytes);
        if n_slots == 0 {
            continue; // cannot seat even one block of this class
        }
        left -= n_slots * slot_bytes;
        out[i] = n_slots;
    }
    out
}

/// Owned, never-resized slot storage, addressed through a raw pointer so that per-slot references
/// never alias (see the module doc's soundness rules). Zero-initialized, matching the calloc
/// contract every backend allocation in this workspace follows.
struct Arena {
    ptr: *mut u8,
    total: usize,
    slot_bytes: usize,
}

// SAFETY: `Arena` is a plain byte region. It carries no interior references and no thread-affine
// state; every access goes through the `unsafe` accessors below, whose contracts (upheld by
// `HostPager`'s locking) are what make concurrent use sound — not any property of the pointer
// itself. Sharing it across threads is therefore as safe as the accessors' callers make it.
unsafe impl Send for Arena {}
// SAFETY: as for `Send` above: a shared `Arena` exposes nothing but its `unsafe` accessors.
unsafe impl Sync for Arena {}

impl Arena {
    fn new(n_slots: usize, slot_bytes: usize) -> Result<Self> {
        let total = n_slots.checked_mul(slot_bytes).ok_or_else(|| {
            Error::backend(format!(
                "host pager: {n_slots}-slot x {slot_bytes}-byte arena overflows usize"
            ))
        })?;
        if total > isize::MAX as usize || std::alloc::Layout::from_size_align(total, 1).is_err() {
            return Err(Error::backend(format!(
                "host pager: {n_slots}-slot x {slot_bytes}-byte arena ({total} bytes) exceeds \
                 maximum allocation size"
            )));
        }
        let buf = vec![0u8; total].into_boxed_slice();
        // Leak the box and keep only the pointer: holding both a `Box` and a raw pointer would
        // mean every access aliases the box's own reference, which is exactly the aliasing this
        // arena has to avoid. `Drop` reconstitutes it.
        let ptr = Box::into_raw(buf) as *mut u8;
        Ok(Self {
            ptr,
            total,
            slot_bytes,
        })
    }

    fn offset(&self, slot: u32) -> usize {
        slot as usize * self.slot_bytes
    }

    /// Address of `slot`'s first byte. The exclusivity argument belongs at the site that forms a
    /// `&mut` from it, which is the one place that can make it (see [`HostPager::pin`]'s fill).
    ///
    /// # Safety
    /// `slot` must be one of the arena's slots and `len <= slot_bytes`.
    unsafe fn slot_ptr(&self, slot: u32, len: usize) -> *mut u8 {
        debug_assert!(len <= self.slot_bytes);
        debug_assert!(self.offset(slot) + len <= self.total);
        // SAFETY: the caller names a slot of this arena, so the offset is within its allocation.
        unsafe { self.ptr.add(self.offset(slot)) }
    }

    /// # Safety
    /// `slot` must be one of the arena's slots and `len <= slot_bytes`, and no writer may be active
    /// on the slot while the returned slice lives: its block is `Ready`, and either the caller
    /// holds a pin on it or it holds the residency lock.
    unsafe fn slot_ref(&self, slot: u32, len: usize) -> &[u8] {
        debug_assert!(len <= self.slot_bytes);
        debug_assert!(self.offset(slot) + len <= self.total);
        // SAFETY: in bounds and free of writers, both by this function's contract.
        std::slice::from_raw_parts(self.ptr.add(self.offset(slot)), len)
    }
}

impl Drop for Arena {
    fn drop(&mut self) {
        // SAFETY: `ptr` came from `Box::into_raw` of a `[u8]` of exactly `total` bytes, and no
        // `Pin` can outlive the `HostPager` that owns this arena (their lifetimes are tied).
        unsafe {
            drop(Box::from_raw(std::ptr::slice_from_raw_parts_mut(
                self.ptr, self.total,
            )));
        }
    }
}

/// Whether a resident slot's bytes are usable yet. A block becomes `Loading` under the lock and
/// `Ready` once its fill returns; a failed fill removes it entirely, so a retry re-reads rather
/// than serving a half-filled slot.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum SlotState {
    Loading,
    Ready,
}

struct Inner {
    pager: Pager,
    state: HashMap<BlockId, SlotState>,
    descs: HashMap<BlockId, BlockDesc>,
    /// Blocks [`HostPager::fill`] has missed on at least once — the admission doorkeeper.
    ///
    /// A tier ABOVE this one keeps its own resident set, and it only calls down on ITS misses. On
    /// the first pass nothing is resident up there, so every block calls down and a
    /// first-miss-admits arena fills with the prefix the tier above is about to keep forever —
    /// blocks that then never call down again, holding slots that can never be hit. Measured on
    /// Qwen3-14B: 4 of 9 slots per pool dead, 44% of the arena.
    ///
    /// Requiring a SECOND miss fixes it with no knowledge of the tier above: a block that tier
    /// keeps resident never misses twice, so it is never admitted, and the arena fills with exactly
    /// the blocks that do keep coming back. Bounded by the pool's block count (one bit of interest
    /// per registered block), not by traffic.
    missed_once: HashSet<BlockId>,
    /// Blocks [`HostPager::pin`] has read from the tier below at least once, so a later read of
    /// one counts as a re-read ([`HostPagerStats::rereads`]).
    read_once: HashSet<BlockId>,
}

/// What [`HostPager::fill`] did with one block.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Fill {
    /// Resident: copied out of the arena, nothing read.
    Hit,
    /// Read into a free arena slot, then copied out. The block is now resident.
    Admitted,
    /// The arena was full, so the block was read straight into the caller's buffer and left
    /// unresident. One copy instead of two — see [`HostPager::fill`] for why that is the right
    /// trade on a sweep.
    Streamed,
}

/// Cumulative tier activity. The residency half comes from the [`Pager`]; the I/O half is what
/// says whether a good hit rate was earned or was never tested.
#[derive(Debug, Clone, Copy)]
pub struct HostPagerStats {
    pub pager: PagerStats,
    /// Blocks actually read from the tier below.
    pub reads: u64,
    pub bytes_read: u64,
    /// Of those reads, how many went STRAIGHT to the caller because the arena was full
    /// ([`Fill::Streamed`]). `reads - streamed` is what the arena absorbed.
    pub streamed: u64,
    /// Time spent inside those reads, summed over every reading thread, in nanoseconds. Reads that
    /// overlap each count in full, so this over-states wall time; `bytes_read` over it is the rate
    /// one read sees, not the device's.
    pub read_ns: u64,
    /// Of the reads [`HostPager::pin`] made, how many were of a block it had read before (evicted
    /// since), and the time they took (part of `read_ns`). A file read the OS still caches costs a
    /// copy, not a disk read, so the time per first read against the time per re-read says how
    /// much of a run's re-reading the OS file cache absorbed.
    pub rereads: u64,
    pub reread_ns: u64,
}

/// A fixed-budget host cache of uniform `slot_bytes` blocks, read in place.
pub struct HostPager {
    inner: Mutex<Inner>,
    /// Signalled whenever a block leaves [`SlotState::Loading`] — waiters for a block another
    /// thread is filling park here rather than reading its half-written slot.
    ready: Condvar,
    arena: Arena,
    io: Arc<dyn BlockIo>,
    slot_bytes: usize,
    /// How many blocks may be resident. Equal to the arena's slot count, EXCEPT in the arena-less
    /// mode built by [`HostPager::stream_only`], where it is zero and every fill streams.
    max_resident: usize,
    reads: AtomicU64,
    bytes_read: AtomicU64,
    streamed: AtomicU64,
    read_ns: AtomicU64,
    rereads: AtomicU64,
    reread_ns: AtomicU64,
}

impl HostPager {
    /// The residency lock. Poisoned only by a panic of another thread while it held the lock,
    /// which is a broken pager invariant: nothing here can serve bytes after that.
    fn lock(&self) -> MutexGuard<'_, Inner> {
        self.inner
            .lock()
            .expect("no thread panicked holding the host pager's residency lock")
    }

    /// Release the lock until a fill finishes (or fails). The caller takes it again and re-reads
    /// the state.
    fn wait_for_fill(&self, inner: MutexGuard<'_, Inner>) {
        drop(
            self.ready
                .wait(inner)
                .expect("no thread panicked holding the host pager's residency lock"),
        );
    }

    /// `n_slots` slots of `slot_bytes` each — the tier's whole budget, allocated up front so a
    /// budget that does not fit fails here rather than part-way through a generation.
    ///
    /// `n_slots` must be at least the number of blocks one caller pins simultaneously, times the
    /// number of concurrent callers (`infr serve`'s `--parallel`) — a [`Self::fill`] in progress
    /// counts as a caller pinning one block; a [`Self::read`] holds no pin and does not count.
    /// Below that floor [`Self::pin`] returns the exhaustion error rather than evicting a block
    /// someone is reading.
    pub fn new(n_slots: usize, slot_bytes: usize, io: Arc<dyn BlockIo>) -> Result<Self> {
        if n_slots == 0 || slot_bytes == 0 {
            return Err(Error::backend(format!(
                "host pager: a {n_slots}-slot x {slot_bytes}-byte arena holds nothing"
            )));
        }
        if u32::try_from(n_slots).is_err() {
            return Err(Error::backend(format!(
                "host pager: {n_slots} slots exceeds maximum u32 slot index"
            )));
        }
        let arena = Arena::new(n_slots, slot_bytes)?;
        Ok(Self {
            inner: Mutex::new(Inner {
                pager: Pager::new(n_slots),
                state: HashMap::new(),
                descs: HashMap::new(),
                missed_once: HashSet::new(),
                read_once: HashSet::new(),
            }),
            ready: Condvar::new(),
            arena,
            io,
            slot_bytes,
            max_resident: n_slots,
            reads: AtomicU64::new(0),
            bytes_read: AtomicU64::new(0),
            streamed: AtomicU64::new(0),
            read_ns: AtomicU64::new(0),
            rereads: AtomicU64::new(0),
            reread_ns: AtomicU64::new(0),
        })
    }

    /// A tier with NO arena: every [`Self::fill`] reads its block straight into the caller's
    /// buffer, and nothing is ever cached here.
    ///
    /// # Why an arena-less tier exists
    /// On a UNIFIED-memory device the arena ABOVE this one already lives in host RAM and is
    /// GPU-accessible. A host cache beneath it would be a second copy of the same bytes in the same
    /// RAM, readable only by the CPU — strictly worse than making the arena above bigger. But the
    /// tier below still has a job: serving that arena's misses by BLOCK-GRANULAR positioned reads
    /// (with [`crate::blockio`]'s concurrent reader) instead of through the GGUF mapping, whose
    /// page cache evicts by recency and so thrashes on the cyclic sweep a forward pass performs —
    /// the pathology this whole feature exists to fix (`docs/perf/results.md`).
    ///
    /// So on unified memory the ladder is `DISK → GPU-accessible RAM` with no host cache in
    /// between, and this is the bottom of it.
    ///
    /// `slot_bytes` still bounds what one block may be, because the caller's destination (a staging
    /// ring region) is sized from it. [`Self::pin`] and [`Self::try_pin`] are refused: they hand out
    /// a borrow of arena bytes, and there are none.
    pub fn stream_only(slot_bytes: usize, io: Arc<dyn BlockIo>) -> Result<Self> {
        if slot_bytes == 0 {
            return Err(Error::backend(
                "host pager: a stream-only tier still needs a non-zero block stride".to_string(),
            ));
        }
        Ok(Self {
            inner: Mutex::new(Inner {
                // One nominal slot so the bookkeeping type stays uniform; `max_resident == 0`
                // is what actually prevents admission, and nothing ever reaches this pager's
                // slot-handing paths (`fill` short-circuits, `pin` is refused).
                pager: Pager::new(1),
                state: HashMap::new(),
                descs: HashMap::new(),
                missed_once: HashSet::new(),
                read_once: HashSet::new(),
            }),
            ready: Condvar::new(),
            arena: Arena::new(0, slot_bytes)?,
            io,
            slot_bytes,
            max_resident: 0,
            reads: AtomicU64::new(0),
            bytes_read: AtomicU64::new(0),
            streamed: AtomicU64::new(0),
            read_ns: AtomicU64::new(0),
            rereads: AtomicU64::new(0),
            reread_ns: AtomicU64::new(0),
        })
    }

    /// Whether this tier caches anything, or only reads through ([`Self::stream_only`]).
    pub fn caches(&self) -> bool {
        self.max_resident > 0
    }

    /// Declare where one block's bytes live. Called once per block at load; a block must be
    /// registered before it can be pinned.
    pub fn register(&self, desc: BlockDesc) -> Result<()> {
        let n = desc.nbytes();
        if n > self.slot_bytes {
            return Err(Error::backend(format!(
                "host pager: block {} is {n} bytes, slot stride is {}",
                desc.id, self.slot_bytes
            )));
        }
        self.lock().descs.insert(desc.id, desc);
        Ok(())
    }

    /// How many bytes `id` occupies, or `None` if it was never registered. A tier above sizes its
    /// own slot against this rather than re-deriving the group's byte total from the model.
    pub fn block_bytes(&self, id: BlockId) -> Option<usize> {
        self.lock().descs.get(&id).map(|d| d.nbytes())
    }

    /// Record this tier's residency calls into `file` (`paging.trace`; see
    /// [`crate::pager::trace`]), labelled `label` with `n_blocks` blocks. Call it before the first
    /// pin or fill. An arena-less ([`Self::stream_only`]) tier records nothing: its pager is never
    /// called.
    pub fn trace_to(
        &self,
        file: &Arc<crate::pager::trace::TraceFile>,
        label: String,
        n_blocks: usize,
    ) -> Result<()> {
        if !self.caches() {
            return Ok(());
        }
        let info = crate::pager::trace::PoolInfo {
            tier: crate::pager::trace::Tier::Dram,
            label,
            n_blocks,
        };
        Ok(self.lock().pager.trace_to(file, info)?)
    }

    /// Flush this tier's trace, if it has one (see [`Pager::flush_trace`]).
    pub fn flush_trace(&self) -> Result<()> {
        Ok(self.lock().pager.flush_trace()?)
    }

    /// Open a new touch batch — same meaning as [`Pager::begin_batch`].
    pub fn begin_batch(&self) {
        self.lock().pager.begin_batch();
    }

    pub fn stats(&self) -> HostPagerStats {
        HostPagerStats {
            pager: self.lock().pager.stats(),
            reads: self.reads.load(Ordering::Relaxed),
            bytes_read: self.bytes_read.load(Ordering::Relaxed),
            streamed: self.streamed.load(Ordering::Relaxed),
            read_ns: self.read_ns.load(Ordering::Relaxed),
            rereads: self.rereads.load(Ordering::Relaxed),
            reread_ns: self.reread_ns.load(Ordering::Relaxed),
        }
    }

    /// Read `desc` from the tier below into `dst`, timing it into `read_ns`. Returns the time.
    fn read_below(&self, desc: &BlockDesc, dst: &mut [u8]) -> Result<u64> {
        let t = std::time::Instant::now();
        let r = self.io.read_block(desc, dst);
        let ns = u64::try_from(t.elapsed().as_nanos()).unwrap_or(u64::MAX);
        self.read_ns.fetch_add(ns, Ordering::Relaxed);
        r.map(|()| ns)
    }

    /// Bytes this tier's arena occupies.
    pub fn arena_bytes(&self) -> usize {
        self.arena.total
    }

    /// One slot's byte stride — every block in this pager is at most this large.
    pub fn slot_bytes(&self) -> usize {
        self.slot_bytes
    }

    /// Blocks this tier may hold resident — `0` for an arena-less [`Self::stream_only`] tier, whose
    /// bookkeeping still carries one nominal slot it never uses.
    pub fn n_slots(&self) -> usize {
        self.max_resident
    }

    /// Pin `id`'s bytes, reading them from the tier below if they are not resident.
    ///
    /// Blocks on I/O when it misses, and blocks while another thread fills the same block — but
    /// never waits for a pin to be released: a caller that finds every slot pinned gets the
    /// exhaustion error instead, because waiting on an unordered set of pins acquired one at a time
    /// is a deadlock, not a slow path.
    pub fn pin(&self, id: BlockId, insert: Insert) -> Result<Pin<'_>> {
        if !self.caches() {
            // A `Pin` borrows arena bytes and there are none. Refuse rather than hand back a
            // zero-length view of an empty arena, which would decode as silent garbage.
            return Err(Error::backend(format!(
                "host pager: block {id} was pinned on an arena-less (stream-only) tier — this \
                 tier serves `fill` into a caller's buffer and has nothing to borrow"
            )));
        }
        let (slot, desc) = loop {
            let mut inner = self.lock();
            if !inner.descs.contains_key(&id) {
                return Err(Error::backend(format!(
                    "host pager: block {id} was never registered"
                )));
            }
            // Being filled by someone else: wait for them rather than read a half-written slot.
            if inner.state.get(&id) == Some(&SlotState::Loading) {
                self.wait_for_fill(inner);
                continue;
            }
            // A hit goes through `resolve_and_pin` too, not the hit-only probe: it is what applies
            // `insert` to a hit, and without it the LRU order is admission order.
            match inner.pager.resolve_and_pin(id, insert) {
                // Resident and readable: take the pin and go.
                Some(Resolution::Hit { slot })
                    if inner.state.get(&id) == Some(&SlotState::Ready) =>
                {
                    return Ok(self.pinned(id, slot, &inner));
                }
                Some(Resolution::Hit { slot }) => {
                    // Resident with no state entry cannot happen: state and residency are set
                    // together under this lock. Treat it as a fill to re-establish the invariant
                    // rather than handing out bytes nothing wrote.
                    debug_assert!(false, "resident block {id} had no slot state");
                    inner.state.insert(id, SlotState::Loading);
                    break (slot, inner.descs[&id].clone());
                }
                Some(Resolution::Miss { slot, evicted }) => {
                    if let Some(e) = evicted {
                        inner.state.remove(&e);
                    }
                    inner.state.insert(id, SlotState::Loading);
                    break (slot, inner.descs[&id].clone());
                }
                None => {
                    return Err(Error::backend(format!(
                        "host pager: every slot of the {}-slot host cache is pinned, so block {id} \
                         cannot be admitted. Raise the host paging budget (paging.dram) — it must \
                         hold at least one working set per concurrent request.",
                        inner.pager.n_slots()
                    )))
                }
            }
        };

        // Taken first, so nothing between here and `Ready` — the slot arithmetic included — can
        // unwind past a `Loading` block.
        let claim = Claim { pager: self, id };
        // Fill outside the lock: this is disk I/O, and holding the residency lock across it would
        // stall every other block's hit. The claim on `slot` is exclusive per the module doc (the
        // block is `Loading` and pinned by this thread), which is what makes the write sound.
        let len = desc.nbytes();
        // SAFETY: this thread set `id` to `Loading` under the lock, after the pager assigned it
        // `slot` and pinned it. A pinned block is never an eviction victim, so no other thread can
        // be handed this slot; a thread wanting this same block sees `Loading` and waits instead of
        // reading. That makes this `&mut` the only reference to these bytes for its whole life,
        // which ends before the state flips to `Ready` below. The pager hands out only slots of
        // the arena's count, and `len <= slot_bytes` per `register`.
        let dst = unsafe { std::slice::from_raw_parts_mut(self.arena.slot_ptr(slot, len), len) };
        let ns = self.read_below(&desc, dst)?;
        std::mem::forget(claim);
        let mut inner = self.lock();
        inner.state.insert(id, SlotState::Ready);
        if !inner.read_once.insert(id) {
            self.rereads.fetch_add(1, Ordering::Relaxed);
            self.reread_ns.fetch_add(ns, Ordering::Relaxed);
        }
        self.reads.fetch_add(1, Ordering::Relaxed);
        self.bytes_read.fetch_add(len as u64, Ordering::Relaxed);
        let pin = self.pinned(id, slot, &inner);
        drop(inner);
        self.ready.notify_all();
        Ok(pin)
    }

    /// Deliver `id`'s bytes into `dst`, admitting the block only while the arena has room.
    ///
    /// The PARTITION shape of the tier (`docs/internals/disk-streaming.md` §3.6), for a caller that
    /// copies the bytes straight out — a GPU staging ring — rather than reading the slot in place:
    ///
    /// - resident: copied out of the arena, nothing read;
    /// - not resident, a slot free AND this block has missed before: read into the arena, then
    ///   copied out. The arena fills once;
    /// - otherwise: read STRAIGHT into `dst`, residency untouched.
    ///
    /// The "has missed before" condition is the admission doorkeeper (`Inner::missed_once`) and it
    /// is what keeps the arena from filling with the tier above's permanently-resident prefix.
    ///
    /// That last case is why this exists. Admitting by eviction would spend the copy AND evict a
    /// block whose next use is sooner: under a cyclic sweep the block that just missed is the one
    /// whose next use is furthest away, so a full arena is already holding the right set and the
    /// rest should stream through with ONE copy instead of two. A cache that keeps churning is the
    /// [`Self::pin`] shape, and that is the right one for MoE, where routing is skewed and
    /// unpredictable — not for a sweep.
    ///
    /// `dst` must be at least the block's length; only that prefix is written.
    ///
    /// There is no insertion-policy argument because nothing would read it: the LRU order exists to
    /// choose a victim, and this never has one. A caller that mixed this with [`Self::pin`] on one
    /// pager would make the order matter again — nothing does (a background reader beside pinning
    /// callers uses [`Self::read`] instead), and the cold-end insert below is the conservative
    /// choice if one ever did.
    ///
    /// While it copies a hit out, or reads an admitted block, this call holds a pin on the block,
    /// so it counts towards the floor [`Self::new`] states as one more concurrent caller.
    pub fn fill(&self, id: BlockId, dst: &mut [u8]) -> Result<Fill> {
        // `(admitted slot, descriptor)` — the slot is `None` when this call will stream.
        let (slot, desc) = loop {
            let mut inner = self.lock();
            let Some(desc) = inner.descs.get(&id).cloned() else {
                return Err(Error::backend(format!(
                    "host pager: block {id} was never registered"
                )));
            };
            let n = desc.nbytes();
            if dst.len() < n {
                return Err(Error::backend(format!(
                    "host pager: block {id} is {n} bytes, its destination {}",
                    dst.len()
                )));
            }
            if inner.state.get(&id) == Some(&SlotState::Ready) {
                if let Some(slot) = inner.pager.pin_if_resident(id) {
                    let pin = self.pinned(id, slot, &inner);
                    drop(inner); // copy out of the arena without holding every other block's lock
                    dst[..pin.len()].copy_from_slice(&pin);
                    return Ok(Fill::Hit);
                }
            }
            if inner.state.get(&id) == Some(&SlotState::Loading) {
                self.wait_for_fill(inner);
                continue;
            }
            // Room to admit, and has this block earned admission? Only a FREE slot counts —
            // `Pager::take_slot_opt` drains the free list before it evicts, so this is exactly the
            // "admits without evicting" test — and only a block that has missed BEFORE is admitted,
            // so the tier above's permanently-resident prefix never takes a slot (see
            // `Inner::missed_once`).
            if inner.pager.resident_count() < self.max_resident && !inner.missed_once.insert(id) {
                match inner.pager.resolve_and_pin(id, Insert::Cold) {
                    Some(Resolution::Miss { slot, evicted }) => {
                        debug_assert!(evicted.is_none(), "a free slot cannot have evicted");
                        inner.state.insert(id, SlotState::Loading);
                        break (Some(slot), desc);
                    }
                    // Resident without a state entry, or every slot pinned. Neither is reachable
                    // here (the `Ready` arm above covers the first, and this path pins only across
                    // its own fill), and both are correctly served by streaming the block.
                    _ => break (None, desc),
                }
            }
            break (None, desc);
        };

        let Some(slot) = slot else {
            // Streamed: no arena involvement at all, so no lock and no residency change.
            let n = desc.nbytes();
            self.read_below(&desc, &mut dst[..n])?;
            self.reads.fetch_add(1, Ordering::Relaxed);
            self.bytes_read.fetch_add(n as u64, Ordering::Relaxed);
            self.streamed.fetch_add(1, Ordering::Relaxed);
            return Ok(Fill::Streamed);
        };
        // See `pin`: claimed before anything that can unwind.
        let claim = Claim { pager: self, id };

        // Admitting: fill the slot outside the lock, exactly as `pin` does and under the same
        // exclusivity argument (this thread set `Loading` and holds the pin).
        let n = desc.nbytes();
        // SAFETY: see `pin`'s fill — identical claim, identical proof.
        let arena = unsafe { std::slice::from_raw_parts_mut(self.arena.slot_ptr(slot, n), n) };
        self.read_below(&desc, arena)?;
        std::mem::forget(claim);
        let mut inner = self.lock();
        inner.state.insert(id, SlotState::Ready);
        self.reads.fetch_add(1, Ordering::Relaxed);
        self.bytes_read.fetch_add(n as u64, Ordering::Relaxed);
        // The guard adopts the pin `resolve_and_pin` took and releases it on drop, so the copy
        // below runs with the slot un-evictable and nothing is released twice.
        let pin = self.pinned(id, slot, &inner);
        drop(inner);
        // Notify parked waiters as soon as the slot is `Ready` and the lock is released, before
        // copying into `dst`, so an unwind during the copy can never deadlock waiters.
        self.ready.notify_all();
        dst[..n].copy_from_slice(&pin);
        drop(pin);
        Ok(Fill::Admitted)
    }

    /// Deliver `id`'s bytes into `dst` without taking a slot or a pin: a resident block is copied
    /// out of the arena ([`Fill::Hit`], moving no counter), any other is read straight into `dst`
    /// ([`Fill::Streamed`]) and stays unresident, whether or not it has missed before.
    ///
    /// For a caller running BESIDE this tier's pinning callers whose bytes are never asked for
    /// here again — the VRAM pager's background fill reader, whose blocks the arena above keeps
    /// for good. Because it holds no pin, it adds nothing to the floor [`Self::new`] states and
    /// can never make a [`Self::pin`] find every slot pinned; because it admits nothing, it keeps
    /// no copy here at all.
    ///
    /// The hit copy runs under the residency lock instead of under a pin, so a concurrent
    /// [`Self::pin`] waits for it (one block's memcpy) rather than failing. `dst` must be at least
    /// the block's length; only that prefix is written.
    pub fn read(&self, id: BlockId, dst: &mut [u8]) -> Result<Fill> {
        let desc = loop {
            let inner = self.lock();
            let Some(desc) = inner.descs.get(&id).cloned() else {
                return Err(Error::backend(format!(
                    "host pager: block {id} was never registered"
                )));
            };
            let n = desc.nbytes();
            if dst.len() < n {
                return Err(Error::backend(format!(
                    "host pager: block {id} is {n} bytes, its destination {}",
                    dst.len()
                )));
            }
            match inner.state.get(&id) {
                Some(SlotState::Loading) => {
                    self.wait_for_fill(inner);
                    continue;
                }
                Some(SlotState::Ready) => {
                    if let Some(slot) = inner.pager.slot_of(id) {
                        // SAFETY: `id` is `Ready` in `slot`, and this thread holds the lock. A slot
                        // is written only for a `Loading` block, and only after the lock assigned
                        // it that slot — which needs `id` evicted first, an eviction that cannot
                        // happen while the lock is held. So no writer is active on these bytes for
                        // as long as this reference lives (it ends before the lock drops);
                        // concurrent `Pin` readers only read. `n <= slot_bytes` per `register`.
                        let src = unsafe { self.arena.slot_ref(slot, n) };
                        dst[..n].copy_from_slice(src);
                        return Ok(Fill::Hit);
                    }
                    break desc;
                }
                None => break desc,
            }
        };
        let n = desc.nbytes();
        self.read_below(&desc, &mut dst[..n])?;
        self.reads.fetch_add(1, Ordering::Relaxed);
        self.bytes_read.fetch_add(n as u64, Ordering::Relaxed);
        self.streamed.fetch_add(1, Ordering::Relaxed);
        Ok(Fill::Streamed)
    }

    /// Pin `id` only if it is already resident and readable — never reads from the tier below.
    ///
    /// Two callers, one shape: a reader re-borrowing a block it already pinned (the CPU op body,
    /// after its pre-step), and a tier above probing before going one tier down. Neither is a
    /// residency DECISION, so this moves no counter — see [`Pager::repin`]. A caller that wants the
    /// probe counted keeps its own tally.
    pub fn try_pin(&self, id: BlockId) -> Option<Pin<'_>> {
        if !self.caches() {
            return None; // nothing is ever resident on an arena-less tier
        }
        let mut inner = self.lock();
        if inner.state.get(&id) != Some(&SlotState::Ready) {
            return None;
        }
        let slot = inner.pager.repin(id)?;
        Some(self.pinned(id, slot, &inner))
    }

    /// Make `id`, if resident, the next block this tier evicts: its caller is done with it for a
    /// long while ([`Pager::demote`]). Reads nothing and frees nothing; a pin held on it still
    /// protects it, and a later pin finds it resident if nothing needed its slot first.
    pub fn demote(&self, id: BlockId) {
        if !self.caches() {
            return; // nothing is ever resident on an arena-less tier
        }
        self.lock().pager.demote(id);
    }

    /// Build the `Pin` for an already-pinned, `Ready` block. Takes the guard by reference to make
    /// the caller prove it holds the lock while reading the descriptor's length.
    fn pinned(&self, id: BlockId, slot: u32, inner: &Inner) -> Pin<'_> {
        let len = inner.descs[&id].nbytes();
        // SAFETY: `id` is `Ready` (fully written) and pinned by this caller, so it cannot be
        // evicted and no writer is active on `slot`; `len <= slot_bytes` per `register`.
        let bytes = unsafe { self.arena.slot_ref(slot, len) };
        Pin {
            pager: self,
            id,
            bytes,
        }
    }

    fn unpin(&self, id: BlockId) {
        // Poison-tolerant: `Pin::drop` also runs while unwinding, where a second panic would abort.
        self.inner
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .pager
            .unpin(id);
    }
}

/// A `Loading` claim on a slot whose fill has not completed. Forgotten once the read succeeds;
/// dropped — on an `Err` from the read or a panic out of it alike — it drops the block entirely:
/// leaving it resident would serve a partly-written slot to the next caller, and leaving it
/// `Loading` would park every waiter on `ready` for good. The pin `resolve_and_pin` took goes with
/// it.
struct Claim<'a> {
    pager: &'a HostPager,
    id: BlockId,
}

impl Drop for Claim<'_> {
    fn drop(&mut self) {
        // Poison-tolerant: this also runs while unwinding, where a second panic would abort.
        let mut inner = self
            .pager
            .inner
            .lock()
            .unwrap_or_else(PoisonError::into_inner);
        inner.state.remove(&self.id);
        inner.pager.unpin(self.id);
        inner.pager.evict(self.id);
        drop(inner);
        self.pager.ready.notify_all();
    }
}

/// A borrowed, un-evictable view of one block's bytes. Dropping it releases the pin.
///
/// `Debug` prints the block id and length only — a slot holds megabytes of weights, and a `Debug`
/// that dumps them turns one `expect_err` in a test into an unreadable wall.
pub struct Pin<'a> {
    pager: &'a HostPager,
    id: BlockId,
    bytes: &'a [u8],
}

impl std::ops::Deref for Pin<'_> {
    type Target = [u8];
    fn deref(&self) -> &[u8] {
        self.bytes
    }
}

impl std::fmt::Debug for Pin<'_> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("Pin")
            .field("block", &self.id)
            .field("bytes", &self.bytes.len())
            .finish()
    }
}

impl Drop for Pin<'_> {
    fn drop(&mut self) {
        self.pager.unpin(self.id);
    }
}

#[cfg(test)]
#[path = "hostpager/hostpager_tests.rs"]
mod tests;
