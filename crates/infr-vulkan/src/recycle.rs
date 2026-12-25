//! A cache of the per-forward `Activations` buffers, so a forward does not open and destroy
//! pool blocks.
//!
//! A forward allocates its transient buffers and frees them all again. The pool destroys a
//! shared block the moment its last allocation is freed, unless it is the last open block of its
//! memory type (`pool`'s module documentation), and a type's next block is a size the type's
//! open blocks decide (`pool::allocation_sizes`): a forward whose buffers fill several blocks opens
//! them and destroys them again every time, at a cost of a `vkAllocateMemory` and a
//! `vkFreeMemory` each. At the default `memory.retain_mib` of 0 the pool keeps no block but a
//! type's last one, so the backend keeps the buffers instead: a dropped `Activations` buffer in a
//! shared block goes into a [`Recycler`], still allocated from the pool, and the next
//! `Activations` request of the same size takes it back out. In steady state a forward's live set
//! repeats, so none of its allocations reaches the pool.
//!
//! What is held is what a free would have returned, so every tally that follows the allocator
//! (`device_used`, the pool's blocks) still counts a held buffer; only the
//! activation tally (`act_live`) does not, since the buffer is not live, and a buffer taken back
//! out is charged to it again. The held bytes are [`VulkanShared::act_held`].
//!
//! They are given back to the pool ([`VulkanShared::release_recycled`]), which then destroys its
//! empty blocks (`Pool::release`), when an allocation is refused or fails (`make_buf_ex`,
//! `check_vram_budget`), when a KV buffer is refused for the allocation count, when a
//! unified-memory spill or an `INFR_KV_OVERFLOW` placement would send a buffer off the device
//! without them, and at teardown, without the trim ([`VulkanShared::drain_recycled`]). With the
//! pool's empty device-local blocks they are what this backend holds that nothing uses
//! ([`VulkanShared::reclaimable`], an estimate). A reading of the free memory
//! (`VulkanBackend::vram`) carries that in `VramInfo::held`, and the ceiling a plan budgets
//! against (`VramInfo::alloc_room`) leaves it out, exactly as the allocation guard counts it as in
//! use; a reading drains nothing.

use std::collections::{BTreeMap, HashMap, VecDeque};
use std::sync::atomic::Ordering;
use std::time::{Duration, Instant};

use ash::vk;
use heapr::Allocation;
use heapr_vulkan::Location;

use crate::{Backing, VkBuffer, VulkanBackend, VulkanShared, heap_readings_from};

/// The longest [`VulkanShared::release_recycled`] waits for the driver's reading to show what it
/// freed.
const RELEASE_SETTLE: Duration = Duration::from_millis(250);

/// How often [`VulkanShared::release_recycled`] reads the driver's budget while it waits.
const RELEASE_POLL: Duration = Duration::from_millis(1);

/// A heap's `(size, device-local, heapBudget, heapUsage)`, as [`crate::heap_readings_from`] reads
/// it.
type HeapReading = (u64, bool, u64, u64);

/// `heapBudget` less `heapUsage`, summed over the heaps the allocation guard counts
/// ([`crate::heap_counted`]), signed and unclamped. The guard's own free figure clamps each heap
/// at 0 and at the heap's size and saturates at `max_vram`, so on an oversubscribed heap or
/// under a limit it does not rise by what a release freed; this difference does, and it is over
/// the guard's heap set so that, on unified memory, a heap losing budget as another loses usage
/// shows as no rise.
fn guard_headroom(readings: &[HeapReading], uma: bool) -> i128 {
    readings
        .iter()
        .filter(|&&(_, device_local, _, _)| crate::heap_counted(uma, device_local))
        .map(|&(_, _, budget, usage)| i128::from(budget) - i128::from(usage))
        .sum()
}

/// Whether a settle has done: the headroom reached `target` (or passed it), or `waited` reached
/// `cap`, after which the decision is taken on what is read.
fn settled(headroom: i128, target: i128, waited: Duration, cap: Duration) -> bool {
    headroom >= target || waited >= cap
}

/// Poll `read` every `poll` until the guard's headroom over its readings has risen by at least
/// `gone` from `before`, or `cap` has passed. A rise past `gone` ends it at once: a driver can
/// move several heaps for one block. Returns whether the rise was seen.
fn wait_for_rise(
    uma: bool,
    before: &[HeapReading],
    gone: u64,
    mut read: impl FnMut() -> Vec<HeapReading>,
    cap: Duration,
    poll: Duration,
) -> bool {
    let target = guard_headroom(before, uma).saturating_add(i128::from(gone));
    let started = Instant::now();
    loop {
        let headroom = guard_headroom(&read(), uma);
        if settled(headroom, target, started.elapsed(), cap) {
            return headroom >= target;
        }
        std::thread::sleep(poll);
    }
}

/// The bookkeeping of the cache: items by the exact size they serve, a budget in bytes, and
/// least-recently-put eviction. Holds no device state, so what it decides is tested without a GPU.
///
/// Items of one size are kept oldest first, so taking one (the newest) and evicting one (the
/// oldest) are both at the ends of its queue, and `order` finds the oldest of all sizes.
pub struct Recycler<T> {
    /// The most bytes held at once; `0` holds nothing.
    budget: u64,
    held: u64,
    /// Counts the puts, so an item's age is a comparison and names it.
    clock: u64,
    /// Per size: `(put_at, bytes, item)`, oldest first.
    by_size: HashMap<usize, VecDeque<(u64, u64, T)>>,
    /// Every held item's `put_at`, with its size.
    order: BTreeMap<u64, usize>,
}

impl<T> Recycler<T> {
    pub(crate) fn new(budget: u64) -> Self {
        Self {
            budget,
            held: 0,
            clock: 0,
            by_size: HashMap::new(),
            order: BTreeMap::new(),
        }
    }

    /// Whether anything can be held at all.
    #[cfg(test)]
    pub(crate) fn enabled(&self) -> bool {
        self.budget > 0
    }

    /// The bytes held now.
    pub(crate) fn held_bytes(&self) -> u64 {
        self.held
    }

    /// How many items are held.
    #[cfg(test)]
    pub(crate) fn len(&self) -> usize {
        self.order.len()
    }

    /// Take out an item put in for `size`, the one put last when several were.
    pub(crate) fn take(&mut self, size: usize) -> Option<T> {
        let queue = self.by_size.get_mut(&size)?;
        let (put_at, bytes, item) = queue.pop_back()?;
        if queue.is_empty() {
            self.by_size.remove(&size);
        }
        self.order.remove(&put_at);
        self.held -= bytes;
        Some(item)
    }

    /// Take out the item put first, of any size.
    fn pop_oldest(&mut self) -> Option<T> {
        let (put_at, size) = self.order.pop_first()?;
        let queue = self
            .by_size
            .get_mut(&size)
            .expect("an ordered item is held");
        let (at, bytes, item) = queue.pop_front().expect("an ordered item is held");
        debug_assert_eq!(at, put_at);
        if queue.is_empty() {
            self.by_size.remove(&size);
        }
        self.held -= bytes;
        Some(item)
    }

    /// Hold `item`, which serves requests of `size` and counts `bytes` against the budget, and
    /// return what the caller now has to free: the oldest items, as many as it takes to stay
    /// within the budget, or `item` itself when it alone is over the budget (a budget of `0`
    /// included).
    #[must_use = "what comes back is no longer held and has to be freed"]
    pub(crate) fn put(&mut self, size: usize, bytes: u64, item: T) -> Vec<T> {
        if bytes > self.budget {
            return vec![item];
        }
        let mut evicted = Vec::new();
        while self.held + bytes > self.budget {
            evicted.extend(self.pop_oldest());
        }
        self.clock += 1;
        self.held += bytes;
        self.order.insert(self.clock, size);
        self.by_size
            .entry(size)
            .or_default()
            .push_back((self.clock, bytes, item));
        evicted
    }

    /// Take out everything held, oldest first.
    pub(crate) fn drain(&mut self) -> Vec<T> {
        let mut all = Vec::with_capacity(self.order.len());
        while let Some(item) = self.pop_oldest() {
            all.push(item);
        }
        all
    }
}

/// A dropped `Activations` buffer in a shared block, kept with its allocation. The size it
/// serves is the cache's key, not stored here.
pub struct HeldBuf {
    buffer: vk::Buffer,
    alloc: Allocation,
    /// Where the allocation is in host memory (`Backing::Pooled`'s pointer), kept with it.
    mapped: Option<*mut u8>,
    /// The buffer's `VkBuffer::mem_size`.
    mem_size: u64,
}

impl HeldBuf {
    pub(crate) fn new(
        buffer: vk::Buffer,
        alloc: Allocation,
        mapped: Option<*mut u8>,
        mem_size: u64,
    ) -> Self {
        Self {
            buffer,
            alloc,
            mapped,
            mem_size,
        }
    }
}

impl VulkanShared {
    /// Keep `held`, a dropped `Activations` buffer that serves requests of `size`, for the next
    /// forward; or free it here when the cache is off or it alone is over the budget. What the
    /// budget pushes out to make room is freed here too. The caller has nothing left to free.
    ///
    /// Not for a poisoned backend, whose callers leak what the GPU may still use (`gpu_wait`):
    /// `VkBuffer::drop` returns before asking.
    pub(crate) fn hold_activations(&self, size: usize, held: HeldBuf) {
        let bytes = held.alloc.size();
        let rejected = {
            let mut cache = self
                .act_recycler
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            let rejected = cache.put(size, bytes, held);
            self.act_held.store(cache.held_bytes(), Ordering::Relaxed);
            rejected
        };
        for held in rejected {
            self.free_held(held);
        }
    }

    /// An estimate of the device memory this backend holds that nothing uses, which
    /// [`release_recycled`] gives back: the bytes of the held activation buffers
    /// ([`VulkanShared::act_held`]) plus, on a device that reports a live memory budget, the
    /// bytes of the pool's empty device-local blocks ([`crate::pool::Pool::empty_bytes`]). The
    /// allocation guard counts both as in use. Without a live budget the guard charges each
    /// allocation its own size from `device_used`, which an empty block is not in, so those blocks
    /// are already room there and are not counted again.
    ///
    /// Neither a lower nor an upper bound on what a release returns to the device. A held buffer
    /// is a live allocation, so a block holding one is not empty and not in the second term; the
    /// release frees the buffer, and the trim then destroys the whole block when nothing else
    /// lives in it, which returns the block's size, more than the buffers' bytes. A held buffer
    /// that shares its block with a live one returns nothing.
    ///
    /// Takes the pool's lock, so it is never read under it.
    ///
    /// [`release_recycled`]: Self::release_recycled
    pub(crate) fn reclaimable(&self) -> u64 {
        let empty = if self.has_mem_budget {
            self.pool.empty_bytes()
        } else {
            0
        };
        self.act_held.load(Ordering::Relaxed).saturating_add(empty)
    }

    /// Give back to the pool everything the cache holds, then destroy the pool's empty blocks
    /// ([`crate::pool::Pool::release`]), among them those the held buffers emptied: the held bytes
    /// plus the trimmed blocks' bytes, so non-zero whenever either gave anything back. A poisoned
    /// backend leaks both instead, as it does any buffer (`gpu_wait`).
    ///
    /// With a live memory budget it then waits, for at most [`RELEASE_SETTLE`], until the headroom
    /// ([`guard_headroom`]) has risen by at least the bytes of the blocks (shared, personal and
    /// dedicated) the release destroyed in the memory types of the heaps the guard counts. Every
    /// caller decides on a budget reading taken next, and a driver can go on counting a freed
    /// block against its budget for a while after `vkFreeMemory`, even once its `heapUsage` has
    /// dropped. The headroom is summed over the heaps the guard counts, which on
    /// unified memory is every heap: the guard judges the retried allocation on that sum, and a
    /// heap can lose budget as another loses usage, so a device-local reading alone would end the
    /// wait while the guard still sees nothing. The destroyed bytes are taken over the same heaps,
    /// host types included on unified memory, so the target is the whole rise the guard's sum
    /// should show. The unified-memory spill's own first decision (`device_local_room`) reads the
    /// device-local heaps alone, which the wait does not single out: the sum can reach its target
    /// while the device-local part still lags. The headroom is signed and unclamped because the
    /// guard's own free figure is clamped per heap and at `max_vram` and would then never show
    /// the release. A larger rise ends the wait at once. Without a live budget the guard reads
    /// `device_used`, which the frees have already moved; under Mesa ANV's budget ceiling
    /// (`BudgetCeiling::AnvTracked`) the driver's free figure does not follow this process's own
    /// allocations, so there is nothing to wait for either. A caller that reads no budget next
    /// takes [`release_recycled_unsettled`](Self::release_recycled_unsettled).
    pub(crate) fn release_recycled(&self) -> u64 {
        let anv = matches!(
            self.budget_ceiling.get(),
            Some(Some(crate::BudgetCeiling::AnvTracked(_)))
        );
        let settle = self.has_mem_budget && !anv && !self.poisoned();
        let uma = self.caps.unified_memory;
        let watch = settle.then(|| {
            let counted = crate::CountedHeaps::read(self).counted_types();
            (counted, heap_readings_from(self))
        });
        let (freed, gone) =
            self.release_counting(|ty| watch.as_ref().is_some_and(|(counted, _)| counted[ty]));
        if let Some((_, before)) = watch
            && gone > 0
        {
            wait_for_rise(
                uma,
                &before,
                gone,
                || heap_readings_from(self),
                RELEASE_SETTLE,
                RELEASE_POLL,
            );
        }
        freed
    }

    /// [`release_recycled`](Self::release_recycled) without the wait for the driver's budget
    /// reading: for a caller that decides on something the release has already moved, such as the
    /// count of live `VkDeviceMemory` objects.
    pub(crate) fn release_recycled_unsettled(&self) -> u64 {
        self.release_counting(|_| false).0
    }

    /// [`release_recycled_unsettled`](Self::release_recycled_unsettled), with the bytes by which
    /// the blocks of the memory types `counted` accepts shrank: both figures from one hold of the
    /// pool's lock ([`crate::pool::Pool::release`]), so no other thread's allocation or free moves
    /// the second.
    fn release_counting(&self, counted: impl Fn(usize) -> bool) -> (u64, u64) {
        let all = self.take_recycled();
        let freed: u64 = all.iter().map(|held| held.alloc.size()).sum();
        if self.poisoned() {
            return (freed, 0);
        }
        // Held buffers are `GpuOnly`, which the pool's own frees are charged for.
        for held in &all {
            self.memory_plan
                .release(held.alloc.memory_type(), held.alloc.size());
        }
        self.device_used.fetch_sub(freed, Ordering::Relaxed);
        let (buffers, allocs): (Vec<vk::Buffer>, Vec<Allocation>) = all
            .into_iter()
            .map(|held| (held.buffer, held.alloc))
            .unzip();
        let released = self.pool.release(allocs, counted);
        for buffer in buffers {
            // SAFETY: the buffers left the cache and their allocations were freed just above, so
            // this is their only owner; the backend is not poisoned, and that the GPU is done with
            // them rests on the same rule as `VkBuffer::drop`.
            unsafe { self.device.destroy_buffer(buffer, None) };
        }
        (freed + released.trimmed, released.destroyed)
    }

    /// Give back to the pool everything the cache holds, and nothing more: the bytes freed. For
    /// the teardown, where the pool goes next. A poisoned backend leaks it instead.
    pub(crate) fn drain_recycled(&self) -> u64 {
        let all = self.take_recycled();
        let mut freed = 0;
        for held in all {
            freed += held.alloc.size();
            self.free_held(held);
        }
        freed
    }

    /// Empty the cache: its buffers are the caller's to free.
    fn take_recycled(&self) -> Vec<HeldBuf> {
        let mut cache = self
            .act_recycler
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let all = cache.drain();
        self.act_held.store(0, Ordering::Relaxed);
        all
    }

    /// Free one buffer that was held: its allocation, then the buffer object.
    fn free_held(&self, held: HeldBuf) {
        if self.poisoned() {
            return;
        }
        self.free_pooled(held.alloc, Location::GpuOnly);
        // SAFETY: `held` left the cache, so this is the only owner of the buffer; the backend is
        // not poisoned, and that the GPU is done with it rests on the same rule as
        // `VkBuffer::drop`.
        unsafe { self.device.destroy_buffer(held.buffer, None) };
    }
}

impl VulkanBackend {
    /// A held `Activations` buffer of `bytes`, if the cache has one. The caller charges it to the
    /// activation tally like any other and fills it as `alloc` and `alloc_uninit` fill a new one.
    pub(crate) fn recycled_activations(&self, bytes: usize) -> Option<VkBuffer> {
        let held = {
            let mut cache = self
                .shared
                .act_recycler
                .lock()
                .expect("act_recycler lock poisoned");
            let held = cache.take(bytes)?;
            self.shared
                .act_held
                .store(cache.held_bytes(), Ordering::Relaxed);
            held
        };
        let buf = VkBuffer {
            shared: std::sync::Arc::clone(&self.shared),
            buffer: held.buffer,
            backing: Backing::Pooled(std::mem::ManuallyDrop::new(held.alloc), held.mapped),
            size: bytes,
            mem_size: held.mem_size,
            location: Location::GpuOnly,
            sub_offset: 0,
            own_addr: None,
            act_bytes: 0,
            non_coherent: None,
        };
        // What a dispatch last rounded into this handle is not what the next one writes.
        self.shared.precision.forget(buf.precision_key());
        Some(buf)
    }

    /// [`VulkanShared::release_recycled`].
    pub(crate) fn release_recycled(&self) -> u64 {
        self.shared.release_recycled()
    }

    /// The bytes the cache holds now: allocated from the pool, owned by no live buffer.
    pub fn activations_held(&self) -> u64 {
        self.shared.act_held.load(Ordering::Relaxed)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Put `n` items of one size and `bytes` each, named by their number.
    fn fill(r: &mut Recycler<u32>, size: usize, bytes: u64, n: u32) {
        for i in 0..n {
            assert!(r.put(size, bytes, i).is_empty());
        }
    }

    #[test]
    fn an_item_comes_back_for_its_exact_size_only() {
        let mut r = Recycler::new(1 << 20);
        assert!(r.put(100, 128, 7).is_empty());
        assert_eq!(r.held_bytes(), 128);
        assert_eq!(r.take(99), None, "a smaller size must not take it");
        assert_eq!(r.take(101), None, "a larger size must not take it");
        assert_eq!(r.held_bytes(), 128, "a miss takes nothing out");
        assert_eq!(r.take(100), Some(7));
        assert_eq!(r.held_bytes(), 0);
        assert_eq!(r.take(100), None, "an item is taken once");
    }

    #[test]
    fn the_item_put_last_is_the_one_taken() {
        let mut r = Recycler::new(1 << 20);
        fill(&mut r, 64, 64, 3);
        assert_eq!(r.take(64), Some(2));
        assert_eq!(r.take(64), Some(1));
        assert_eq!(r.take(64), Some(0));
    }

    #[test]
    fn the_oldest_items_go_first_when_the_budget_is_passed() {
        let mut r = Recycler::new(300);
        assert!(r.put(1, 100, 10).is_empty());
        assert!(r.put(2, 100, 20).is_empty());
        assert!(r.put(3, 100, 30).is_empty());
        assert_eq!(r.held_bytes(), 300, "exactly the budget fits");
        assert_eq!(r.put(4, 100, 40), vec![10], "the first put goes");
        assert_eq!(r.held_bytes(), 300);
        // A taken item is not the oldest any more; the next eviction passes it by.
        assert_eq!(r.take(2), Some(20));
        assert!(r.put(5, 100, 50).is_empty());
        assert_eq!(r.put(6, 100, 60), vec![30]);
        assert_eq!(r.len(), 3);
    }

    #[test]
    fn a_large_item_evicts_as_many_as_it_takes() {
        let mut r = Recycler::new(300);
        fill(&mut r, 1, 100, 3);
        assert_eq!(r.put(2, 250, 99), vec![0, 1, 2]);
        assert_eq!(r.held_bytes(), 250);
        assert_eq!(r.take(2), Some(99));
    }

    #[test]
    fn an_item_over_the_budget_by_itself_is_handed_back_and_evicts_nothing() {
        let mut r = Recycler::new(100);
        assert!(r.put(1, 60, 1).is_empty());
        assert_eq!(r.put(2, 101, 2), vec![2]);
        assert_eq!(r.held_bytes(), 60, "what was held stays");
        assert_eq!(r.take(1), Some(1));
    }

    #[test]
    fn a_budget_of_zero_holds_nothing() {
        let mut r = Recycler::new(0);
        assert!(!r.enabled());
        assert_eq!(
            r.put(1, 1, 5),
            vec![5],
            "even one byte is over a budget of none"
        );
        assert_eq!(r.held_bytes(), 0);
        assert_eq!(r.take(1), None);
        assert_eq!(r.len(), 0);
    }

    #[test]
    fn draining_returns_everything_oldest_first_and_empties_the_cache() {
        let mut r = Recycler::new(1 << 20);
        for (size, item) in [(3, 30), (1, 10), (2, 20)] {
            assert!(r.put(size, 64, item).is_empty());
        }
        assert_eq!(r.drain(), vec![30, 10, 20]);
        assert_eq!(r.held_bytes(), 0);
        assert_eq!(r.len(), 0);
        assert_eq!(r.take(1), None);
        assert!(r.drain().is_empty());
        assert!(r.put(1, 64, 1).is_empty(), "it holds again after a drain");
    }

    const MIB: u64 = 1 << 20;
    const POLL: Duration = Duration::from_millis(1);
    const WAIT_MAX: Duration = Duration::from_millis(40);

    /// A two-heap part's heaps: host (heap 0) and device-local (heap 1), with the host heap's
    /// budget and the device-local heap's usage as given.
    fn two_heaps(host_budget: u64, dl_usage: u64) -> Vec<HeapReading> {
        vec![
            (10_000 * MIB, false, host_budget, 500 * MIB),
            (20_000 * MIB, true, 19_000 * MIB, dl_usage),
        ]
    }

    /// Plays `seq` as the successive readings, repeating the last.
    fn playing(seq: Vec<Vec<HeapReading>>) -> impl FnMut() -> Vec<HeapReading> {
        let mut i = 0;
        move || {
            let r = seq[i.min(seq.len() - 1)].clone();
            i += 1;
            r
        }
    }

    #[test]
    fn a_settle_keeps_waiting_while_the_guards_sum_has_not_moved() {
        let gone = 33 * MIB;
        let before = two_heaps(9_000 * MIB, 600 * MIB);
        // The host heap loses budget as the device-local heap loses usage: the device-local
        // reading rises at once and the guard's sum does not.
        let lagging = two_heaps(9_000 * MIB - 37 * MIB, 600 * MIB - gone);
        let caught_up = two_heaps(9_000 * MIB, 600 * MIB - gone);
        let started = Instant::now();
        assert!(
            !wait_for_rise(
                true,
                &before,
                gone,
                playing(vec![lagging.clone()]),
                WAIT_MAX,
                POLL
            ),
            "a device-local rise the host heap's budget loss cancels is not the release"
        );
        assert!(started.elapsed() >= WAIT_MAX, "it waited out its cap");
        assert!(
            wait_for_rise(
                true,
                &before,
                gone,
                playing(vec![lagging, caught_up]),
                WAIT_MAX,
                POLL
            ),
            "a rise of the destroyed bytes ends the wait"
        );
    }

    #[test]
    fn a_discrete_card_waits_on_its_device_local_heaps_alone() {
        let gone = 33 * MIB;
        let before = two_heaps(9_000 * MIB, 600 * MIB);
        // The host heap's budget loss is not the guard's business on a discrete card.
        let after = two_heaps(9_000 * MIB - 37 * MIB, 600 * MIB - gone);
        assert!(wait_for_rise(
            false,
            &before,
            gone,
            playing(vec![after]),
            WAIT_MAX,
            POLL
        ));
    }

    #[test]
    fn an_oversubscribed_heap_still_shows_the_release() {
        let gone = 33 * MIB;
        // Usage past budget: the guard's clamped free figure reads 0 before and after.
        let before = vec![(10_000 * MIB, true, 9_000 * MIB, 9_500 * MIB)];
        let after = vec![(10_000 * MIB, true, 9_000 * MIB, 9_500 * MIB - gone)];
        assert!(wait_for_rise(
            true,
            &before,
            gone,
            playing(vec![after]),
            WAIT_MAX,
            POLL
        ));
    }

    #[test]
    fn a_rise_past_the_destroyed_bytes_ends_the_settle_at_once() {
        let before = two_heaps(9_000 * MIB, 600 * MIB);
        let after = two_heaps(9_000 * MIB, 600 * MIB - 3 * 33 * MIB);
        let started = Instant::now();
        assert!(wait_for_rise(
            true,
            &before,
            33 * MIB,
            playing(vec![after]),
            WAIT_MAX,
            POLL
        ));
        assert!(started.elapsed() < WAIT_MAX);
    }

    #[test]
    fn the_settle_ends_at_its_cap_whatever_the_figure_reads() {
        assert!(!settled(0, 1, WAIT_MAX - POLL, WAIT_MAX));
        assert!(settled(0, 1, WAIT_MAX, WAIT_MAX));
        assert!(settled(1, 1, Duration::ZERO, WAIT_MAX));
    }

    #[test]
    fn a_target_that_includes_the_host_bytes_is_not_met_by_a_host_only_rise() {
        let before = two_heaps(9_000 * MIB, 600 * MIB);
        // The release destroyed 20 MiB of device-local blocks and 10 MiB of host ones. The
        // host heap's headroom has risen by more than its blocks (its budget came back) while
        // the device-local heap has not moved: the device-local bytes alone would call that
        // settled.
        let host_back = two_heaps(9_000 * MIB + 25 * MIB, 600 * MIB);
        assert!(wait_for_rise(
            true,
            &before,
            20 * MIB,
            playing(vec![host_back.clone()]),
            WAIT_MAX,
            POLL
        ));
        assert!(!wait_for_rise(
            true,
            &before,
            30 * MIB,
            playing(vec![host_back]),
            WAIT_MAX,
            POLL
        ));
    }

    #[test]
    fn a_memory_type_takes_its_heaps_counted_flag() {
        let mut mp = vk::PhysicalDeviceMemoryProperties {
            memory_type_count: 4,
            ..Default::default()
        };
        for (ty, heap) in [0, 1, 1, 2].into_iter().enumerate() {
            mp.memory_types[ty].heap_index = heap;
        }
        let heaps = |counted: [bool; 3]| crate::CountedHeaps {
            mp,
            counted: counted.to_vec(),
            total: 0,
            reading: None,
        };
        assert_eq!(heaps([true; 3]).counted_types(), [true; 4]);
        assert_eq!(
            heaps([false, true, true]).counted_types(),
            [false, true, true, true]
        );
    }
}
