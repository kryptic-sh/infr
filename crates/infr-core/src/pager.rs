//! Generic, backend-agnostic block-paging bookkeeping: a fixed-slot LRU cache mapping an opaque
//! `BlockId` to a slot index, for any backend that wants to keep a working set of uniform-ish
//! byte blocks resident in a budget smaller than the full set.
//!
//! This module holds ONLY the host-side residency/eviction *decision* (no GPU types, no bytes) —
//! [`Pager::touch`] is pure bookkeeping, cheap to unit test without a device. A backend wraps this
//! with the actual VRAM arena + device LUT buffer + upload machinery (see `infr-vulkan`'s
//! `GpuPager`) and drives it by calling `touch` for every block a dispatch is about to read,
//! before recording that dispatch.
//!
//! ## Today: MoE expert paging
//! The Vulkan MoE lowering plugs in `BlockId = (layer, role, expert_id)` packed into a `u32` (see
//! `infr-vulkan`'s `pager` module) with a demand/LRU policy — an expert is paged in on first use
//! by a layer and evicted least-recently-used when the arena is full.
//!
//! ## Dense layer streaming
//! The second policy reuses the SAME slot bookkeeping for `BlockId = layer_idx` (or a per-tensor
//! block within a layer) in a dense model whose weights don't fit VRAM: a dense forward visits
//! layers in a fixed, known order every step, so residency is schedule-driven via
//! [`Pager::schedule`] (a stable resident prefix, near Belady's optimum — see its doc) rather than
//! demand/LRU. The PREFETCH side (staging layer `l+1`'s bytes while `l` executes) is the
//! backend's job — `infr-vulkan`'s `DensePagerSession` records uploads ahead of GPU execution
//! through its pipelined ring; this module stays pure residency/eviction bookkeeping.
//!
//! ## Data structure
//! Everything but the `BlockId → slot` map is indexed by slot: the block there, its batch epoch
//! and its pin count. Recency is an intrusive doubly linked list over the slots (`lru`), coldest
//! first: an MRU touch moves a slot to the hot end and a cold-end insert links it at the other,
//! each a few index writes. The victim is the first slot from the cold end that is not protected
//! (pinned, or touched by the current batch), so choosing one costs the protected slots it walks
//! past rather than a scan of the whole cache. A group touch puts one node for the whole group in
//! the same list (`groups`' module doc says how it ranks the members).
//!
//! ## Instruments
//! [`trace`] records a pool's calls (`paging.trace`) and replays them; [`sim`] replays a trace
//! under other eviction policies (Belady's optimum among them) without a model; [`shapes`]
//! generates the access patterns real sessions make, for the simulator and the replay benchmark
//! (`tests/pager_bench.rs`).
use std::collections::HashMap;
use std::hash::{BuildHasherDefault, Hasher};

mod groups;
mod lru;
#[cfg(test)]
mod reference;
pub mod shapes;
pub mod sim;
pub mod trace;

use lru::{Lru, Node};
use trace::{Call, Outcome};

/// Opaque identifier for one pageable block. The pager never interprets this — callers pack
/// whatever key space they need (an expert id, a `(layer, role, expert)` tuple, a layer index for
/// the planned dense-streaming policy, ...) into it.
pub type BlockId = u32;

/// Sentinel LUT value meaning "not resident" — mirrors what a device-side LUT buffer should hold
/// for any block the pager hasn't (yet) admitted, so an accidental stale read is loud (an
/// out-of-range slot index) rather than silently aliasing slot 0.
pub const NOT_RESIDENT: u32 = u32::MAX;

/// Outcome of [`Pager::touch`]: whether the block was already resident (no upload needed) or had
/// to be paged in (possibly evicting another block first).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Resolution {
    /// Already resident at `slot` — no upload needed, LUT already correct.
    Hit { slot: u32 },
    /// Now resident at `slot` after an upload the caller must perform. `evicted` is the block
    /// that previously occupied `slot`, if any (so the caller can invalidate its LUT entry, or
    /// just leave it — it's never read again unless `evicted` is re-touched, which re-admits it
    /// through the normal miss path).
    Miss { slot: u32, evicted: Option<BlockId> },
}

/// Cumulative pager activity — the `INFR_PAGER_STATS` hit-rate counter the task's validation step
/// asks for rides this.
#[derive(Debug, Clone, Copy, Default)]
pub struct PagerStats {
    pub hits: u64,
    pub misses: u64,
    pub evictions: u64,
}

impl PagerStats {
    /// Hit rate over all `touch` calls so far; `1.0` (vacuously) before any calls.
    pub fn hit_rate(&self) -> f64 {
        let total = self.hits + self.misses;
        if total == 0 {
            1.0
        } else {
            self.hits as f64 / total as f64
        }
    }
}

/// `BlockId → slot`, keyed by [`FxHasher`]. The keys are caller-packed `BlockId`s, opaque to the
/// pager but chosen by the engine, not by an adversary, so SipHash's flooding resistance (the
/// default hasher's) buys nothing here and costs most of a hit.
type SlotMap = HashMap<BlockId, u32, BuildHasherDefault<FxHasher>>;

/// rustc-hash 1.x's `FxHasher` step for each word — `hash = (hash.rotate_left(5) ^ word) *`
/// [`FX_SEED`] — finished with a rotate left by [`FX_FINISH_ROTATE`] bits, as rustc-hash 2.x's
/// `finish` does. The rotate is what keeps ids that differ only in high bits (a packing such as
/// `layer << 16 | expert`) apart: the map picks a bucket from the hash's LOW bits, and the low `k`
/// bits of a product depend only on the low `k` bits of the id, so without it every such id would
/// land in one bucket. In-tree ids are dense from 0 (`layer * n_expert + expert` for the MoE
/// pools, a per-pool counter for the CPU and dense ones), which never needed it.
#[derive(Default)]
struct FxHasher(u64);

/// rustc-hash 1.x's multiplier for 64-bit hashes.
const FX_SEED: u64 = 0x51_7c_c1_b7_27_22_0a_95;

/// rustc-hash 2.x's finishing rotate on 64-bit targets.
const FX_FINISH_ROTATE: u32 = 26;

impl FxHasher {
    fn add(&mut self, word: u64) {
        self.0 = (self.0.rotate_left(5) ^ word).wrapping_mul(FX_SEED);
    }
}

impl Hasher for FxHasher {
    fn finish(&self) -> u64 {
        self.0.rotate_left(FX_FINISH_ROTATE)
    }

    /// Byte by byte — not rustc-hash's word-wise `write`; a `u32` key only reaches `write_u32`.
    fn write(&mut self, bytes: &[u8]) {
        for &b in bytes {
            self.add(u64::from(b));
        }
    }

    fn write_u32(&mut self, n: u32) {
        self.add(u64::from(n));
    }
}

/// The block resident in one slot. Meaningless while the slot is free.
#[derive(Debug, Clone, Copy, Default)]
struct Slot {
    id: BlockId,
    /// The [`Pager::begin_batch`] epoch of the block's last touch. Eviction skips blocks touched
    /// in the CURRENT batch — the explicit form of the within-batch safety invariant (MRU ordering
    /// used to carry it implicitly; the scan-resistant [`Pager::touch_cold`] path inserts at the
    /// COLD end, so it needs the epoch guard instead).
    epoch: u64,
    /// Outstanding pins, for a block a caller is READING right now ([`Pager::resolve_and_pin`]).
    /// A pinned block is never an eviction victim — the fallible path skips it, and the infallible
    /// one panics rather than evict it (`take_slot`). The epoch guard cannot express this, because
    /// it is scoped to one dispatch batch while a pin lasts as long as the borrow — a CPU kernel
    /// reads a weight for a whole op, spanning batches.
    pins: u32,
}

/// Whether the block in `s` may be evicted: `guard` applies the batch guard, `pins` the pins.
fn eligible(s: &Slot, guard: bool, pins: bool, cur_epoch: u64) -> bool {
    !(guard && s.epoch == cur_epoch) && !(pins && s.pins > 0)
}

/// Fixed-`n_slots` LRU residency map. `n_slots` slots are handed out first-come (no eviction)
/// until exhausted, then every further miss evicts the least-recently-touched resident block.
///
/// # Within-batch safety
/// A caller MUST resolve every block a single dispatch batch needs (e.g. all `n_used` experts a
/// decode step's top-k picked, or every distinct expert a prefill ubatch's bucket counts named)
/// via `touch` BEFORE recording/dispatching anything that reads the result — and must do so as one
/// uninterrupted sequence of `touch` calls. `touch` marks a block most-recently-used the instant
/// it resolves, and eviction only ever pops the LEAST-recently-used entry, so a block touched
/// earlier in the same batch can never be evicted by a later touch in that SAME batch. This only
/// holds if `n_slots >= ` the number of DISTINCT blocks one batch touches — [`Pager::new`]'s doc
/// repeats this invariant; violating it (a cache budget too small to even hold one batch) is a
/// configuration error the caller should surface, not silently thrash.
pub struct Pager {
    n_slots: usize,
    /// block_id -> slot index for every currently-resident block.
    resident: SlotMap,
    /// Per slot: the block resident there, its epoch and its pins.
    slots: Vec<Slot>,
    /// The recency order of the resident slots (and of the group touches in force).
    lru: Lru,
    /// Slot indices never yet handed out (drained before any eviction kicks in).
    free: Vec<u32>,
    cur_epoch: u64,
    /// How many distinct blocks hold a pin.
    pinned: usize,
    /// Equal-size block groups ([`Self::group_by`]), or `None` for a pager that never groups.
    /// Only the MoE expert pools group; every other consumer pays one test of this field.
    groups: Option<groups::Groups>,
    stats: PagerStats,
    /// `paging.trace`: where this pool's calls are recorded, or `None` (the default), in which
    /// case each entry point pays one test of this field and nothing more.
    trace: Option<Box<trace::Recorder>>,
}

/// Where a miss inserts into the LRU order — the two policies this pager already had, named so a
/// caller can pick one at the call site instead of through three near-identical entry points.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Insert {
    /// Most-recently-used end: recency (`touch`). Right when reuse follows use.
    Mru,
    /// Cold end: scan-resistant / cyclic-sweep (`touch_cold`, `schedule`). Right when the block
    /// just used is the one whose next use is furthest away.
    Cold,
}

impl Pager {
    /// A pager with `n_slots` uniform slots and nothing resident. `n_slots` must be at least the
    /// largest number of distinct blocks any single dispatch batch will `touch` (see the
    /// within-batch safety note) — the pager can't check that itself (it doesn't know about
    /// batches), so a caller sizing `n_slots` from a VRAM budget must clamp it to at least that
    /// floor and error out earlier if the budget can't cover even one batch.
    ///
    /// # Panics
    /// If `n_slots == 0`. A zero-slot pager cannot satisfy even a one-block batch, so there is no
    /// correct behaviour to fall back to: the first `touch` would find `free` empty, find no
    /// resident block to evict, and die inside `Self::take_slot` on an `expect` about that —
    /// a panic that describes the wrong thing entirely, several frames away from the
    /// mistake. Clamping to 1 instead would be worse than either: it manufactures a pager that
    /// silently misses on EVERY touch and evicts the block the caller resolved a moment ago,
    /// violating the within-batch safety invariant above for any batch wider than one block —
    /// precisely the coherent-but-wrong failure this module refuses elsewhere (see `take_slot`'s
    /// batch-overflow assert). The contract quoted above already makes the FLOOR the caller's job,
    /// so a 0 here is a caller bug that must surface at the mistake. The one in-tree caller
    /// (`infr-vulkan`'s `validate_pager_dims`) already rejects a 0-slot budget with a clean `Err`
    /// before constructing anything, so this can only fire for a NEW caller that skipped that step
    /// — never on a shipping path. `new` also runs once per pool at model load, so a check here
    /// costs nothing measurable.
    pub fn new(n_slots: usize) -> Self {
        assert!(
            n_slots >= 1,
            "pager: n_slots must be at least 1 (a zero-slot pager can never satisfy a touch) — \
             size the slot count from the paging budget and reject a budget that can't hold one \
             dispatch batch BEFORE constructing the pager"
        );
        Self {
            n_slots,
            resident: SlotMap::with_capacity_and_hasher(n_slots, Default::default()),
            slots: vec![Slot::default(); n_slots],
            lru: Lru::new(n_slots),
            free: (0..n_slots as u32).rev().collect(), // pop() hands out slot 0 first
            cur_epoch: 0,
            pinned: 0,
            groups: None,
            stats: PagerStats::default(),
            trace: None,
        }
    }

    /// Record every call this pager serves from now on into `file` (see [`trace`]), under a new
    /// pool header built from `info` and this pager's slot count.
    ///
    /// # Panics
    /// If this pager has served a call already. A trace has to start from the empty pager its
    /// replay starts from, or it replays to different outcomes: the recorder is part of
    /// construction, not something to switch on mid-run.
    pub fn trace_to(
        &mut self,
        file: &std::sync::Arc<trace::TraceFile>,
        info: trace::PoolInfo,
    ) -> std::io::Result<()> {
        let fresh = self.resident.is_empty()
            && self.cur_epoch == 0
            && self.free.len() == self.n_slots
            && (self.stats.hits, self.stats.misses) == (0, 0);
        assert!(
            fresh,
            "pager: a trace must start before the first call to replay"
        );
        self.trace = Some(Box::new(trace::Recorder::new(file, &info, self.n_slots)?));
        Ok(())
    }

    /// Hand this pool's buffered trace events to its file and flush the file. A no-op without a
    /// trace. An error means the trace is incomplete (a write failed; recording stopped there).
    pub fn flush_trace(&mut self) -> std::io::Result<()> {
        match self.trace.as_mut() {
            Some(t) => t.flush(),
            None => Ok(()),
        }
    }

    #[inline(always)]
    fn record(&mut self, call: Call, outcome: Outcome) {
        if let Some(t) = self.trace.as_mut() {
            t.record(call, outcome);
        }
    }

    /// Open a new touch batch (one dispatch's worth of `touch`/`touch_cold` calls). Blocks
    /// touched under the current epoch are never eviction victims, which makes the within-batch
    /// safety invariant explicit for BOTH insertion orders (classic MRU and `touch_cold`'s
    /// cold-end scan inserts, where LRU position alone no longer protects batch siblings).
    pub fn begin_batch(&mut self) {
        self.cur_epoch += 1;
        self.record(Call::BeginBatch, Outcome::Done);
    }

    pub fn n_slots(&self) -> usize {
        self.n_slots
    }

    pub fn stats(&self) -> PagerStats {
        self.stats
    }

    /// Number of currently-resident blocks (== `n_slots` once the cache is full).
    pub fn resident_count(&self) -> usize {
        self.resident.len()
    }

    pub fn slot_of(&self, id: BlockId) -> Option<u32> {
        self.resident.get(&id).copied()
    }

    /// Move slot `s` to the most-recently-used end without changing residency.
    fn mark_mru(&mut self, s: u32) {
        if let Some(g) = self.groups.as_mut() {
            g.leave_run(s, self.slots[s as usize].id);
        }
        let n = Lru::slot(s);
        // Unlinked only when just admitted, or while its group's node ranks it (`groups`).
        if self.lru.is_linked(n) {
            self.lru.unlink(n);
        }
        self.lru.push_hot(n);
    }

    /// Take a pin on the block in slot `s`.
    fn pin(&mut self, s: u32) {
        let slot = &mut self.slots[s as usize];
        if slot.pins == 0 {
            self.pinned += 1;
        }
        slot.pins += 1;
    }

    /// The least-recently-used resident block's slot among those not protected: by the batch
    /// guard when `guard` (a block touched in the current batch, directly or through its group's
    /// [`Self::touch_group`]), and by its pins when `pins`. Walks from the cold end, so it costs
    /// the protected blocks it passes.
    fn coldest(&mut self, guard: bool, pins: bool) -> Option<u32> {
        let mut n = self.lru.coldest();
        while n != lru::END {
            let hotter = self.lru.hotter(n);
            match self.lru.node(n) {
                Node::Slot(s) => {
                    let slot = &self.slots[s as usize];
                    if self.groups.as_ref().is_some_and(|g| g.in_run(s, slot.id)) {
                        // A stale position: its group's node ranks it now.
                        self.lru.unlink(n);
                    } else if eligible(slot, guard, pins, self.cur_epoch) {
                        return Some(s);
                    }
                }
                Node::Group(g) => {
                    if let Some(s) = self.group_victim(g, guard, pins) {
                        return Some(s);
                    }
                }
            }
            n = hotter;
        }
        None
    }

    /// `id` becomes resident at `slot` (every miss's admission), touched in the current batch and
    /// unpinned, but not yet in the recency order.
    fn admit(&mut self, id: BlockId, slot: u32) {
        self.group_admit(id, slot);
        self.resident.insert(id, slot);
        self.slots[slot as usize] = Slot {
            id,
            epoch: self.cur_epoch,
            pins: 0,
        };
    }

    /// Remove the block in slot `s` from the cache, returning its id. The slot is the caller's.
    fn remove(&mut self, s: u32) -> BlockId {
        let id = self.slots[s as usize].id;
        self.resident.remove(&id);
        let n = Lru::slot(s);
        if self.lru.is_linked(n) {
            self.lru.unlink(n);
        }
        self.group_removed(id);
        id
    }

    /// Ensure `id` is resident, evicting the least-recently-used unprotected block if the cache
    /// is full. Returns whether it was already resident (caller skips the upload) or had to be
    /// paged in (caller must upload the block's bytes into `slot` and write the device LUT entry
    /// `id -> slot` before any dispatch reads it).
    pub fn touch(&mut self, id: BlockId) -> Resolution {
        let r = self.touch_untraced(id);
        self.record(Call::Touch(id), Outcome::Resolved(r));
        r
    }

    fn touch_untraced(&mut self, id: BlockId) -> Resolution {
        if let Some(&slot) = self.resident.get(&id) {
            self.slots[slot as usize].epoch = self.cur_epoch;
            self.stats.hits += 1;
            self.mark_mru(slot);
            return Resolution::Hit { slot };
        }
        self.stats.misses += 1;
        let (slot, evicted) = self.take_slot();
        self.admit(id, slot);
        self.mark_mru(slot);
        Resolution::Miss { slot, evicted }
    }

    /// Ensure `id` is resident AND pin it, so it cannot be evicted until [`Self::unpin`].
    ///
    /// This is the entry point for a tier whose slots are read DIRECTLY (the host DRAM arena: a
    /// CPU kernel dereferences the slot for a whole op, and a staging copy reads it until the copy
    /// is recorded), as opposed to the VRAM pagers, whose callers upload a slot's bytes and then
    /// let residency ride the batch epoch alone.
    ///
    /// `None` means every resident block is protected right now — all pinned, or all touched by
    /// the current batch — so there is no slot to give. Nothing is evicted, nothing is inserted and
    /// no counter moves in that case: the caller has to release pins (or was sized below its own
    /// working set, which is a configuration error it should report). This is a `None` and not a
    /// panic precisely because it IS reachable at runtime, unlike the unpinned callers' floor.
    ///
    /// On a `Miss` the caller must fill the slot before reading it; on a `Hit` it is already valid.
    /// Either way the block comes back pinned exactly once.
    pub fn resolve_and_pin(&mut self, id: BlockId, insert: Insert) -> Option<Resolution> {
        let r = self.resolve_and_pin_untraced(id, insert);
        self.record(
            Call::ResolveAndPin(id, insert),
            r.map_or(Outcome::Refused, Outcome::Resolved),
        );
        r
    }

    fn resolve_and_pin_untraced(&mut self, id: BlockId, insert: Insert) -> Option<Resolution> {
        if let Some(&slot) = self.resident.get(&id) {
            self.slots[slot as usize].epoch = self.cur_epoch;
            self.stats.hits += 1;
            if insert == Insert::Mru {
                self.mark_mru(slot);
            }
            self.pin(slot);
            return Some(Resolution::Hit { slot });
        }
        let (slot, evicted) = self.take_slot_opt()?;
        self.stats.misses += 1;
        self.admit(id, slot);
        match insert {
            Insert::Mru => self.mark_mru(slot),
            Insert::Cold => self.lru.push_cold(Lru::slot(slot)),
        }
        self.pin(slot);
        Some(Resolution::Miss { slot, evicted })
    }

    /// Take ANOTHER pin on a block that is already resident, without counting anything.
    ///
    /// This is not a residency decision — it is a second borrow of a block the caller has already
    /// resolved (the CPU read path re-borrows what its op's pin pre-step resolved a moment ago).
    /// Counting it would inflate the hit rate by exactly one hit per access, which makes a
    /// thrashing cache report ~50% and a perfect one report 100%: the two become indistinguishable
    /// where it matters. Returns `None` if `id` is not resident.
    pub fn repin(&mut self, id: BlockId) -> Option<u32> {
        let slot = self.repin_untraced(id);
        self.record(Call::Repin(id), Outcome::Slot(slot));
        slot
    }

    fn repin_untraced(&mut self, id: BlockId) -> Option<u32> {
        let slot = *self.resident.get(&id)?;
        self.pin(slot);
        Some(slot)
    }

    /// Pin `id` only if it is ALREADY resident — never reads, never evicts, never inserts.
    ///
    /// The hit-only probe a tier above this one uses to decide between "copy from here" and "go to
    /// the tier below". A hit counts as a hit; a miss counts as nothing, because no residency
    /// decision was made.
    pub fn pin_if_resident(&mut self, id: BlockId) -> Option<u32> {
        let slot = self.pin_if_resident_untraced(id);
        self.record(Call::PinIfResident(id), Outcome::Slot(slot));
        slot
    }

    fn pin_if_resident_untraced(&mut self, id: BlockId) -> Option<u32> {
        let slot = *self.resident.get(&id)?;
        self.slots[slot as usize].epoch = self.cur_epoch;
        self.stats.hits += 1;
        self.pin(slot);
        Some(slot)
    }

    /// Release one pin taken by [`Self::resolve_and_pin`] / [`Self::pin_if_resident`].
    ///
    /// # Panics
    /// If `id` holds no pin. An unbalanced release is not a state to recover from: it would let a
    /// slot be evicted while a reader still holds bytes from it, which is silent wrong output
    /// rather than a failure. The RAII guard in the host tier is what makes this balanced.
    pub fn unpin(&mut self, id: BlockId) {
        let slot = self
            .resident
            .get(&id)
            .map(|&s| &mut self.slots[s as usize])
            .filter(|s| s.pins > 0)
            .unwrap_or_else(|| panic!("pager: unpin of block {id}, which holds no pin"));
        slot.pins -= 1;
        if slot.pins == 0 {
            self.pinned -= 1;
        }
        self.record(Call::Unpin(id), Outcome::Done);
    }

    /// How many distinct blocks are pinned right now — the number a caller sizes `n_slots`
    /// against (see [`Self::resolve_and_pin`]'s `None`).
    pub fn pinned_blocks(&self) -> usize {
        self.pinned
    }

    /// Forget `id` and return its slot to the free list, if it was resident.
    ///
    /// For the caller whose fill FAILED: the slot holds partial bytes, so the block must not stay
    /// resident (the next request would be served that garbage as a hit). This is not a capacity
    /// eviction and is not counted as one — nothing was displaced to make room.
    ///
    /// # Panics
    /// If `id` is pinned. Removing a block someone is reading is the exact failure pins exist to
    /// prevent, so it is a caller bug, not a recoverable state.
    pub fn evict(&mut self, id: BlockId) -> Option<u32> {
        let slot = self.evict_untraced(id);
        self.record(Call::Evict(id), Outcome::Slot(slot));
        slot
    }

    fn evict_untraced(&mut self, id: BlockId) -> Option<u32> {
        let slot = *self.resident.get(&id)?;
        assert!(
            self.slots[slot as usize].pins == 0,
            "pager: evict of pinned block {id}"
        );
        self.remove(slot);
        self.free.push(slot);
        Some(slot)
    }

    /// Move `id` to the cold end of the recency order, if it is resident: its caller will not read
    /// it again for a long while, so it should be the next victim. Residency, pins, the batch
    /// epoch and the counters are unchanged — a pinned or batch-protected block still cannot be
    /// chosen, and a later hit promotes it as usual. Successive demotions put the last one
    /// coldest. Returns its slot, or `None` when it was not resident.
    ///
    /// # Panics
    /// On a grouped pager ([`Self::group_by`]): a member of a touched group ranks by its group's
    /// node, and no caller needs a demotion to override that, so it is refused rather than given
    /// a meaning nothing checks. The host-arena pools, the one caller, never group.
    pub fn demote(&mut self, id: BlockId) -> Option<u32> {
        let slot = self.demote_untraced(id);
        self.record(Call::Demote(id), Outcome::Slot(slot));
        slot
    }

    fn demote_untraced(&mut self, id: BlockId) -> Option<u32> {
        assert!(
            self.groups.is_none(),
            "pager: demote of block {id} on a grouped pager"
        );
        let slot = *self.resident.get(&id)?;
        let n = Lru::slot(slot);
        if self.lru.is_linked(n) {
            self.lru.unlink(n);
        }
        self.lru.push_cold(n);
        Some(slot)
    }

    /// Schedule-driven residency for a DETERMINISTIC cyclic sweep — the dense layer-streaming
    /// policy the module doc names (`BlockId = layer`, every forward pass visits blocks in the
    /// same fixed order). This is NOT demand/LRU: under a cyclic sweep the block whose next use
    /// is FURTHEST away is precisely the one the sweep just passed, so a miss inserts at the COLD
    /// end (it won't be needed again until every other block has been visited) and a hit keeps
    /// its position (promotion would let the sweep evict the stable set). The cache converges to
    /// a stable resident prefix of `n_slots - 1` blocks re-hit every pass plus one churn slot the
    /// remaining blocks cycle through: `n_slots - 1` hits per pass (see
    /// `schedule_cyclic_sweep_keeps_a_stable_prefix`). That is close to Belady's offline optimum
    /// but not equal to it — MIN rotates which blocks it keeps — and in steady state it misses
    /// about `(n_slots - 1) / (n_blocks - 1)` more blocks per pass than MIN, under one (the
    /// simulator measures it: `sim`'s `schedule_on_a_sweep_is_within_one_miss_per_pass_of_belady`).
    ///
    /// Mechanically this shares [`Self::touch_cold`]'s cold-end insertion; it is a separate entry
    /// point because the CONTRACT differs: `touch_cold` promises scan-resistance for full-set
    /// sweeps MIXED with recency (`touch`) traffic on the same pager, while `schedule` promises
    /// the stable prefix for a pager driven EXCLUSIVELY by one fixed cyclic order (dense layer
    /// streaming never mixes policies on a pool). Within-batch safety still rides the batch
    /// epoch ([`Self::begin_batch`]), not insertion order.
    pub fn schedule(&mut self, id: BlockId) -> Resolution {
        let r = self.touch_cold_untraced(id);
        self.record(Call::Schedule(id), Outcome::Resolved(r));
        r
    }

    /// [`Self::touch`]'s SCAN-RESISTANT twin, for full-set sweeps (a batched-prefill layer
    /// pre-ensuring all `n_expert` experts, layer 0..n cyclically): hits keep their LRU position
    /// (no MRU promotion) and misses insert at the COLD end. Under plain LRU a cyclic sweep
    /// larger than the cache is the pathological worst case — every block evicted exactly before
    /// its next use, 0% steady-state reuse (measured on Scout pp512: 768/768 blocks re-uploaded
    /// per rep). Cold insertion makes the sweep churn a single victim region instead and
    /// converges to a stable resident prefix of ~`n_slots` blocks — near the offline-optimal
    /// hit count for a repeated sweep — while recency-driven [`Self::touch`] users (decode's
    /// routed-only path) keep their hot set at the MRU end, out of the sweep's victim zone.
    /// Within-batch safety comes from the batch epoch (see [`Self::begin_batch`]), NOT ordering.
    pub fn touch_cold(&mut self, id: BlockId) -> Resolution {
        let r = self.touch_cold_untraced(id);
        self.record(Call::TouchCold(id), Outcome::Resolved(r));
        r
    }

    fn touch_cold_untraced(&mut self, id: BlockId) -> Resolution {
        if let Some(&slot) = self.resident.get(&id) {
            self.slots[slot as usize].epoch = self.cur_epoch;
            self.stats.hits += 1;
            return Resolution::Hit { slot };
        }
        self.stats.misses += 1;
        let (slot, evicted) = self.take_slot();
        self.admit(id, slot);
        self.lru.push_cold(Lru::slot(slot));
        Resolution::Miss { slot, evicted }
    }

    /// A free slot, evicting if none remain, or `None` when every resident block is protected
    /// (pinned, or touched by the current batch). [`Self::take_slot`] is the infallible form the
    /// unpinned callers use.
    fn take_slot_opt(&mut self) -> Option<(u32, Option<BlockId>)> {
        if let Some(s) = self.free.pop() {
            return Some((s, None));
        }
        // A block is protected by its PIN always, and by the batch epoch only once batches are in
        // use: a caller that never opens one leaves `cur_epoch` at 0, which every block's epoch
        // also is, so an unconditional epoch test would mark the whole cache as in-batch and find
        // no victim at all. (The infallible `take_slot` expresses the same exemption.)
        let victim = self.coldest(self.cur_epoch != 0, true)?;
        let evicted = self.remove(victim);
        self.stats.evictions += 1;
        Some((victim, Some(evicted)))
    }

    /// A free slot, evicting if none remain. The victim is the coldest block NOT touched in the
    /// current batch (epoch guard — see [`Self::begin_batch`]); legacy callers that never open a
    /// batch share epoch 0 everywhere, for which the guard degrades to plain LRU.
    ///
    /// # Panics
    /// If the victim is pinned: the infallible entry points do not look at pins, so a caller that
    /// mixes them with pins on one pager would otherwise have a block evicted under its reader.
    fn take_slot(&mut self) -> (u32, Option<BlockId>) {
        if let Some(s) = self.free.pop() {
            return (s, None);
        }
        // Without batches every block's epoch is the current one, 0, so the guard would protect
        // the whole cache: the legacy caller gets plain LRU.
        let batches = self.cur_epoch != 0;
        let victim = self.coldest(batches, false).unwrap_or_else(|| {
            // Every resident block touched by the CURRENT batch means the batch exceeded
            // n_slots — the sizing floor (`Pager::new`'s doc) was violated upstream. Falling
            // back to plain LRU would silently evict a batch sibling mid-flight (the
            // coherent-but-wrong class); fail loudly instead when batches are in use.
            //
            // Actionable in the voice of the Vulkan VRAM guard (`check_vram_budget`): say what
            // was asked for, say why it cannot be tolerated rather than degraded, and name the
            // knob to turn. The knob is `INFR_CACHE` — the paging budget (`paging.cache`) the
            // seam splits proportionally into per-pool slot counts, so raising it is what makes
            // `n_slots` clear the batch's width. NOT reachable on a default configuration: the
            // MoE seam floors every pool at `min(n_expert, n_blocks)` slots (a batch is one
            // (layer, role) resolution, at most `n_expert` distinct experts) and the dense
            // streaming path opens a fresh batch around each single `schedule` call, so both
            // shipping callers satisfy the floor by construction — reaching this means an
            // explicit `INFR_CACHE` too small for one dispatch, or a new caller that skipped
            // the floor.
            assert!(
                !batches,
                "pager: a single dispatch batch touched more distinct blocks than the \
                 n_slots={} this cache holds — within-batch eviction safety is unsatisfiable. \
                 Refusing to degrade: evicting a block this same batch already resolved \
                 doesn't fail cleanly, it feeds the dispatch another block's bytes (silent \
                 wrong output, not an error). Raise the paging budget (INFR_CACHE) so every \
                 pool gets at least one slot per block a batch touches, or leave it unset to \
                 take the auto budget, which is sized to that floor.",
                self.n_slots
            );
            panic!("pager: a full cache with no resident block to evict")
        });
        let slot = &self.slots[victim as usize];
        assert!(
            slot.pins == 0,
            "pager: touch/touch_cold/schedule would evict block {}, which holds a pin — pins \
             belong to the resolve_and_pin path, which never evicts a pinned block; a pager \
             must not mix the two",
            slot.id
        );
        let evicted = self.remove(victim);
        self.stats.evictions += 1;
        (victim, Some(evicted))
    }
}

/// Upload-ring sizing policy: the configured ring size (`paging.ring`, from `INFR_PAGER_RING` or a
/// config file, in the shared size grammar) wins; otherwise an eighth of the pager budget, clamped
/// to [256 MiB, 2 GiB].
///
/// Bigger halves = fewer pipeline rotations, and each rotation stalls the CPU on the other half's
/// fence — measured on Scout pp512 (miss-heavy steady state, ~22 GB staged/rep): 256 MiB →
/// 224 t/s, 1 GiB → 324, 2 GiB → 404, flat beyond. The budget fraction keeps small explicit
/// `INFR_CACHE` runs from spending most of their grant on staging instead of arena slots.
///
/// Pure budget arithmetic — no device types — so the seam's placement math can price the ring
/// without reaching into a backend crate, and a second paging backend gets the same policy rather
/// than a fourth copy of the clamp. The staging ring ITSELF (the buffers, the fences, the half
/// rotation) stays per-backend.
pub fn ring_bytes(pager_budget: u64, ring: Option<crate::SizeSpec>) -> usize {
    const MIB: u64 = 1024 * 1024;
    // A zero (or absent) override can never be honoured — a 0-byte ring means "never stage a
    // slot" — so it falls through to the budget fraction, exactly as an unparseable value does.
    if let Some(b) = ring.map(|s| s.resolve(0) as usize).filter(|&b| b > 0) {
        return b;
    }
    (pager_budget / 8).clamp(256 * MIB, 2048 * MIB) as usize
}

#[cfg(test)]
#[path = "pager/pager_tests.rs"]
mod tests;
