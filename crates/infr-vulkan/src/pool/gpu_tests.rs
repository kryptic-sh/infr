use std::sync::Arc;

use heapr_vulkan::memory_type_for;
use infr_core::SizeSpec;
use infr_core::backend::{Backend, Buffer, BufferUsage};
use infr_core::config::Config;
use rngr::SplitMix64;

use super::*;
use crate::{Backing, VkBuffer, VulkanBackend, host_mappable, test_config};

const MIB: u64 = 1 << 20;

/// The location `make_alloc` gives each pooled usage the tests allocate.
fn location(usage: BufferUsage) -> Location {
    match usage {
        BufferUsage::Activations => Location::GpuOnly,
        BufferUsage::Staging => Location::CpuToGpu,
        BufferUsage::Readback => Location::GpuToCpu,
        other => panic!("{other:?} is not a pooled usage these tests allocate"),
    }
}

/// What the heap plans a `usage` buffer of `size` bytes commits now, as the guard is told it:
/// its requirements come from a buffer created as `make_buf_ex` creates one, then destroyed.
fn commit_of(be: &VulkanBackend, size: usize, usage: BufferUsage) -> Commit {
    let req = requirements_of(be, size);
    be.shared.pool.inspect(|heap| {
        let ty = memory_type_for(
            heap.backend().memory_properties(),
            location(usage),
            req.memory_type_bits,
        )
        .expect("a memory type takes the buffer");
        let plan = heap
            .plan(&heapr::Request::<VkBackend>::shared(
                ty,
                req.size,
                req.alignment,
            ))
            .expect("a well-formed request");
        charged(&plan, req.size, true)
    })
}

/// The requirements of a buffer of `size` bytes as `make_buf_ex` creates one, which is then
/// destroyed.
fn requirements_of(be: &VulkanBackend, size: usize) -> vk::MemoryRequirements {
    let ci = vk::BufferCreateInfo::default()
        .size(crate::fill_span(size))
        .usage(crate::BUFFER_USAGE)
        .sharing_mode(vk::SharingMode::EXCLUSIVE);
    let device = &be.shared.device;
    // SAFETY: a test's own buffer on its live device, made from a local create info, never bound or
    // submitted.
    let buffer = unsafe { device.create_buffer(&ci, None) }.expect("create_buffer");
    // SAFETY: a test's own buffer on its live device, made from a local create info, never bound or
    // submitted.
    let req = unsafe { device.get_buffer_memory_requirements(buffer) };
    // SAFETY: a test's own buffer on its live device, made from a local create info, never bound or
    // submitted.
    unsafe { device.destroy_buffer(buffer, None) };
    req
}

/// Blocks the heap holds, shared, personal and dedicated, by the adapter's live-block counters.
fn reported_blocks(be: &VulkanBackend) -> usize {
    be.shared.pool.blocks() as usize
}

/// A backend whose `kernels.vulkan.max_vram` leaves its guard `room` bytes above what the
/// process used before it was built (its own construction takes some of that), or `None`,
/// saying so, on a device without a live budget, where the guard charges every request its
/// size.
fn limited(room: u64) -> Option<VulkanBackend> {
    limited_with(room, test_config())
}

/// [`limited`] on `cfg`.
///
/// Pins `memory.placement` to `"device_local"` so the `limited` / `MAX_DEVICE_BLOCK` /
/// `fill_blocks` guard tests exercise device-local block sizing and [`commit_of`] regardless of
/// any user-configured `memory.placement=system` override or device defaults.
fn limited_with(room: u64, mut cfg: Config) -> Option<VulkanBackend> {
    let probe = VulkanBackend::new_with(Arc::new(test_config())).expect("VulkanBackend");
    let v = probe.vram();
    if !v.live {
        infr_testkit::note_skip(&"no VK_EXT_memory_budget, so no block is charged whole");
        return None;
    }
    let used = infr_testkit::settle::settled("the device's memory in use", || {
        let v = probe.vram();
        v.total.saturating_sub(v.available)
    });
    drop(probe);
    // The probe resolved this device's own headroom (`memory.guard_headroom_mib`), which the
    // limited backend keeps: sizing the limit with the generic default would leave a device
    // whose row sets less that many bytes more room than the test asks for.
    cfg.kernels.vulkan.max_vram = Some(SizeSpec::Bytes(used + v.guard_headroom + room));
    cfg.kernels
        .vulkan
        .tune
        .pin("memory.placement", "device_local");
    Some(VulkanBackend::new_with(Arc::new(cfg)).expect("VulkanBackend under a limit"))
}

/// A pooled `Activations` size the guard checks: at least `VRAM_GUARD_MIN_ALLOC`, and small
/// enough for the first block a type opens ([`MIN_DEVICE_BLOCK`]), so it is sub-allocated
/// from a fresh backend and not given a block of its own.
const REQUEST: u64 = VRAM_GUARD_MIN_ALLOC;

/// Holds the heap's books against the backend's own counters of live blocks, which the heap
/// does not feed: for every memory type, the shared, personal and dedicated blocks the heap
/// lists are the ones `vkAllocateMemory` made and `vkFreeMemory` has not freed, and `blocks()`
/// is their total. Returns how many blocks it compared.
fn assert_pool_consistent(be: &VulkanBackend, when: &str) -> usize {
    be.shared.pool.inspect(|heap| {
        let mut compared = 0;
        for ty in heap.types() {
            let s = heap.type_stats(ty);
            let live = heap.backend().live_blocks(ty);
            assert_eq!(
                (s.shared_blocks, s.personal_blocks, s.dedicated_blocks),
                (live.shared, live.personal, live.dedicated),
                "{when}: memory type {ty}: the heap's blocks against the backend's live ones"
            );
            compared += live.total();
        }
        assert_eq!(
            heap.stats().blocks,
            heap.backend().live_total().total(),
            "{when}: the heap's block count against the backend's"
        );
        compared
    })
}

/// A type that holds several shared blocks, each opened at the size its open count gives, and
/// the emptying of such a type: buffers of three quarters of the first block, so each of the
/// first blocks takes fewer of them than the one before and the type grows through several
/// sizes. After every allocation the heap's books are the backend's. Freeing the buffers in
/// the order they were made destroys every block but the last one to empty, which is the
/// largest, and that one stays open and is reused.
#[test]
#[ignore = "requires a Vulkan-capable GPU"]
fn the_pool_follows_blocks_that_grow_and_a_type_that_empties() {
    let be = VulkanBackend::new_with(Arc::new(test_config())).expect("VulkanBackend");
    let size = (MIN_DEVICE_BLOCK / 4 * 3) as usize;
    // The memory type the buffers land in; the backend may hold empty blocks of its own in it
    // (and in others) from construction.
    let req = requirements_of(&be, size);
    let ty = be
        .shared
        .pool
        .inspect(|heap| {
            memory_type_for(
                heap.backend().memory_properties(),
                Location::GpuOnly,
                req.memory_type_bits,
            )
        })
        .expect("a device-local type takes the buffers");
    let stats = || be.shared.pool.inspect(|heap| heap.type_stats(ty));
    let start = stats();
    assert!(
        start.shared_blocks <= 1 && start.empty_blocks == start.shared_blocks,
        "the type starts with at most one empty block: {start:?}"
    );
    let mut live = Vec::new();
    for i in 0..14 {
        live.push(
            be.make_alloc(size, BufferUsage::Activations)
                .expect("pooled alloc"),
        );
        assert_pool_consistent(&be, &format!("after {} buffers", i + 1));
    }
    let grown = stats();
    let sizes = allocation_sizes();
    let expected: u64 = (0..grown.shared_blocks)
        .map(|n| sizes.block_size(false, n))
        .sum();
    assert_eq!(
        grown.shared_bytes, expected,
        "each block opened at the size its open count gives: {grown:?}"
    );
    assert!(
        grown.shared_blocks >= 4,
        "the type grew through several sizes: {grown:?}"
    );
    // Emptied in the order they were made: the first block empties first and goes, and so on,
    // until the newest, largest block empties alone and stays.
    let largest = sizes.block_size(false, grown.shared_blocks - 1);
    for (i, buffer) in live.drain(..).enumerate() {
        drop(buffer);
        assert_pool_consistent(&be, &format!("after {} buffers freed", i + 1));
    }
    let kept = stats();
    assert_eq!(
        (kept.shared_blocks, kept.empty_blocks, kept.shared_bytes),
        (1, 1, largest),
        "the last block to empty is kept, empty, at its own size"
    );
    // It is reused: a buffer lands in it and opens nothing.
    assert_eq!(
        commit_of(&be, size, BufferUsage::Activations),
        Commit::InOpenBlock
    );
    let blocks = reported_blocks(&be);
    let again = be
        .make_alloc(size, BufferUsage::Activations)
        .expect("pooled alloc");
    assert_eq!(reported_blocks(&be), blocks);
    assert_eq!(stats().empty_blocks, 0, "the kept block is in use again");
    assert_pool_consistent(&be, "after reuse");
    drop(again);
}

/// The false refusal: a pooled buffer that fits in the free space of an open block, with less
/// room left under the budget than its own size, commits nothing and is admitted. Charged its
/// size, as the guard once did, it was refused.
#[test]
#[ignore = "requires a Vulkan-capable GPU"]
fn a_pooled_buffer_in_an_open_block_is_admitted_below_its_size() {
    let Some(be) = limited(4 * MAX_DEVICE_BLOCK) else {
        return;
    };
    let first = be
        .make_alloc(REQUEST as usize, BufferUsage::Activations)
        .expect("first pooled buffer");
    assert_eq!(
        commit_of(&be, REQUEST as usize, BufferUsage::Activations),
        Commit::InOpenBlock,
        "the block the first buffer is in has room for a second"
    );
    let step = "room below the request, with a second pooled buffer in the open block";
    let Some((_filler, mut room)) = Room::place(&be, 0..REQUEST, step) else {
        return;
    };
    let blocks = reported_blocks(&be);
    room.read();
    let second = be.make_alloc(REQUEST as usize, BufferUsage::Activations);
    // The buffer commits nothing, so the reading after it is the room it was admitted
    // against. A room that reached the request admits the buffer even charged its size, so
    // the outcome says nothing then, whichever it is.
    room.read();
    if room.moved() {
        room.skipped(step);
        return;
    }
    let second = second.expect("a pooled buffer inside an open block commits nothing");
    assert_eq!(
        reported_blocks(&be),
        blocks,
        "the pool opened a block for the second buffer"
    );
    drop((first, second));
}

/// The mirror: a pooled buffer that no open block has room for opens a whole block, which the
/// guard checks. With room for the buffer but not for the block the schedule would open, the
/// guard refuses that block, and the pool plans the allocation again with a block the buffer's
/// own size, which fits: the buffer lands in a shared block of exactly its size. With room for
/// less than the buffer, that block is refused too, naming it and the limit, before the pool
/// asks the driver for anything.
#[test]
#[ignore = "requires a Vulkan-capable GPU"]
fn a_pooled_buffer_that_opens_a_block_is_refused_by_the_guard() {
    let Some(be) = limited(4 * MAX_DEVICE_BLOCK) else {
        return;
    };
    let ty = device_type_of(&be, REQUEST as usize);
    // Fill the open blocks of the type until the next request would open one.
    let mut held = Vec::new();
    // Blocks grow as the type fills, so the refusal is tested at a block that dwarfs the
    // request: the driver's budget reading is too coarse to place a few MiB of room in.
    let block = loop {
        match commit_of(&be, REQUEST as usize, BufferUsage::Activations) {
            Commit::NewBlock { block, request } if block >= DEDICATED_MIN => {
                assert_eq!(request, REQUEST);
                break block;
            }
            Commit::NewBlock { .. } => held.push(
                be.make_alloc(REQUEST as usize, BufferUsage::Activations)
                    .expect("pooled buffer opening a small block"),
            ),
            Commit::InOpenBlock => {
                assert!(
                    (held.len() as u64) < 2 * DEDICATED_MIN / REQUEST,
                    "more pooled buffers than a block holds, and still room"
                );
                held.push(
                    be.make_alloc(REQUEST as usize, BufferUsage::Activations)
                        .expect("pooled buffer into an open block"),
                );
            }
            other => panic!("a pooled request charged {other:?}"),
        }
    };
    // Room for the request and not for the schedule's block: the guard refuses that block,
    // and the pool opens one the request's size instead.
    let step = "room for the request and not for its block";
    if let Some((filler, mut room)) = Room::place(&be, REQUEST..block, step) {
        let opens = be.shared.pool.opens();
        let shared_before = be.shared.pool.inspect(|heap| heap.type_stats(ty));
        room.read();
        match be.make_alloc(REQUEST as usize, BufferUsage::Activations) {
            Ok(fitted) => {
                let shared_now = be.shared.pool.inspect(|heap| heap.type_stats(ty));
                assert_eq!(
                    shared_now.personal_blocks, shared_before.personal_blocks,
                    "a shared block, not a personal one"
                );
                if room.ensure(be.shared.pool.opens() == opens + 1, "one block was opened") {
                    room.ensure(
                        shared_now.shared_bytes - shared_before.shared_bytes == REQUEST,
                        &format!(
                            "the new shared block is the request's size, not the schedule's \
                             {block} B"
                        ),
                    );
                }
                drop(fitted);
            }
            Err(_) => {
                // Nothing was opened or freed (no empty blocks), so a reading right
                // after catches drift below REQUEST.
                room.read();
                room.failed(
                    "the schedule's block is refused, so the pool opens one the request's size",
                );
            }
        }
        drop(filler);
    }

    // Room for less than the request: the block its size is refused too, and the refusal names
    // that block, not the schedule's. The refusal destroys the pool's empty blocks and tries
    // again when that gave anything back (`make_buf_ex`), so the release is made first, to leave
    // it nothing to free, and the room is placed after it.
    be.shared.release_reclaimable();
    assert_eq!(
        be.shared
            .pool
            .inspect(|heap| heap.types().map(|ty| heap.empty_bytes(ty)).sum::<u64>()),
        0,
        "an empty block is left for the refusal to free"
    );
    let step = "room for less than the request";
    let Some((_filler, mut room)) = Room::place(&be, 0..REQUEST, step) else {
        return;
    };
    let opens = be.shared.pool.opens();
    room.read();
    let refused = match be.make_alloc(REQUEST as usize, BufferUsage::Activations) {
        Err(err) => err.to_string(),
        Ok(buf) => {
            drop(buf);
            room.failed("the guard must refuse a block the budget cannot hold");
            return;
        }
    };
    assert!(
        refused.contains("budget exceeded"),
        "refused by the guard: {refused}"
    );
    let named = format!(
        "{} requested (the new shared block a {} buffer opens)",
        crate::fmt_bytes(REQUEST),
        crate::fmt_bytes(REQUEST),
    );
    assert!(
        refused.contains(&named),
        "the refusal names the request's own block: {refused}"
    );
    assert!(refused.contains("INFR_MAX_VRAM"), "{refused}");
    assert_eq!(be.shared.pool.opens(), opens, "the pool opened a block");
}

fn act_live(be: &VulkanBackend) -> u64 {
    be.shared
        .act_live
        .load(std::sync::atomic::Ordering::Relaxed)
}

fn act_peak(be: &VulkanBackend) -> u64 {
    be.shared
        .act_peak
        .load(std::sync::atomic::Ordering::Relaxed)
}

fn device_used(be: &VulkanBackend) -> u64 {
    be.shared
        .device_used
        .load(std::sync::atomic::Ordering::Relaxed)
}

/// The bytes the heap has allocated.
fn pooled(be: &VulkanBackend) -> u64 {
    be.shared.pool.inspect(|heap| heap.stats().used_bytes)
}

/// Dropping an activation buffer frees it back to the pool and releases its share of the live
/// tally: the live tally goes down on the drop, the peak stays as a high-water mark, and the
/// allocator tallies follow the free.
#[test]
#[ignore = "requires a Vulkan-capable GPU"]
fn dropped_activation_buffer_is_freed_and_live_tallies_stay_exact() {
    let be = VulkanBackend::new_with(Arc::new(test_config())).expect("VulkanBackend");
    let n = 100_000usize;
    let (live0, peak0) = (act_live(&be), act_peak(&be));
    let (used0, pooled0) = (device_used(&be), pooled(&be));

    let a = be.make_alloc(n, BufferUsage::Activations).expect("alloc");
    assert_eq!(act_live(&be), live0 + n as u64);
    let (used_a, pooled_a) = (device_used(&be), pooled(&be));
    assert!(used_a > used0);
    assert_eq!(
        pooled_a - pooled0,
        used_a - used0,
        "the heap and the guard's tally charge the same bytes"
    );
    assert_eq!(
        act_peak(&be),
        peak0.max(live0 + n as u64),
        "the peak records the live high-water mark"
    );
    drop(a);
    assert_eq!(act_live(&be), live0, "a dropped buffer is no longer live");
    assert_eq!(device_used(&be), used0, "a dropped buffer is freed");
    assert_eq!(pooled(&be), pooled0, "the heap allocation is returned");
    assert_eq!(act_peak(&be), peak0.max(live0 + n as u64));
    assert_pool_consistent(&be, "after dropping the buffer");
}

/// The heap's own kinds, by the adapter's count of the blocks each made: a shared range lies
/// in a block the type shares, a request larger than the next shared block gets a personal
/// block, and only a block the caller asked for is dedicated. Each kind moves its own count by
/// one and no other.
#[test]
#[ignore = "requires a Vulkan-capable GPU"]
fn each_kind_of_allocation_adds_a_block_of_its_own_kind() {
    let be = VulkanBackend::new_with(Arc::new(test_config())).expect("VulkanBackend");
    let live = || be.shared.pool.inspect(|heap| heap.backend().live_total());
    // Memory this backend allocated outside the heap: read rather than assumed zero, as its
    // construction could allocate some (it does not: the UMA probe's host import
    // being test-only).
    let outside = || {
        be.shared
            .raw_memory_allocations
            .load(std::sync::atomic::Ordering::Relaxed)
    };
    let kind_of = |buf: &VkBuffer| match &buf.backing {
        Backing::Pooled(a, _) => a.kind(),
        _ => panic!("a pooled buffer was expected"),
    };
    let start = live();

    let shared = be
        .make_alloc(1 << 20, BufferUsage::Activations)
        .expect("shared");
    assert_eq!(kind_of(&shared), AllocationKind::Shared);
    assert_eq!(live().personal, start.personal);
    assert_eq!(live().dedicated, start.dedicated);
    assert_eq!(
        be.device_memory_allocations(),
        live().total() as u64 + outside()
    );

    // Just below the size a request is dedicated at, and past the next block of a backend
    // that has opened few: a block of its own the heap made.
    let personal_size = (DEDICATED_MIN - MIB) as usize;
    let personal = be
        .make_alloc(personal_size, BufferUsage::Activations)
        .expect("personal");
    assert_eq!(
        kind_of(&personal),
        AllocationKind::Personal,
        "{personal_size} B must be past the next block of a fresh backend"
    );
    assert_eq!(
        (live().personal, live().dedicated),
        (start.personal + 1, start.dedicated)
    );

    let dedicated = be
        .make_alloc(DEDICATED_MIN as usize, BufferUsage::Activations)
        .expect("dedicated");
    assert_eq!(kind_of(&dedicated), AllocationKind::Dedicated);
    assert_eq!(
        (live().personal, live().dedicated),
        (start.personal + 1, start.dedicated + 1)
    );
    assert_eq!(
        be.device_memory_allocations(),
        live().total() as u64 + outside()
    );

    drop(personal);
    assert_eq!(
        (live().personal, live().dedicated),
        (start.personal, start.dedicated + 1),
        "a free takes its own block out"
    );
    drop(dedicated);
    assert_eq!(live().dedicated, start.dedicated);
    drop(shared);
    assert_pool_consistent(&be, "after every kind was freed");
}

/// What the count test's script holds.
enum Held {
    /// A `make_buf_ex` buffer: a range of a shared block, a personal block or a dedicated one.
    Pooled(VkBuffer),
    /// A dedicated block in a memory type the backend chose (`alloc_host_mapped`).
    Mapped(VkBuffer),
    /// A P2P export, which holds a `Backing::External` buffer.
    External(#[expect(dead_code, reason = "held only to keep its memory alive")] crate::P2pExport),
}

/// What the script's live buffers account for, counted from the buffers themselves and not
/// from the heap: allocations by kind (a mapped buffer is a dedicated one), the bytes
/// `Allocation::size` says the heap's take, and the `VkDeviceMemory` the backend made outside
/// the pool.
#[derive(Default)]
struct Tally {
    dedicated: usize,
    personal: usize,
    shared: usize,
    pooled_bytes: u64,
    outside_pool: u64,
}

impl Tally {
    fn of<'a>(live: impl IntoIterator<Item = &'a Held>) -> Self {
        let mut t = Self::default();
        for held in live {
            match held {
                Held::Pooled(buf) => {
                    let Backing::Pooled(a, _) = &buf.backing else {
                        panic!("a pooled buffer was expected")
                    };
                    match a.kind() {
                        AllocationKind::Dedicated => t.dedicated += 1,
                        AllocationKind::Personal => t.personal += 1,
                        AllocationKind::Shared => t.shared += 1,
                    }
                    t.pooled_bytes += a.size();
                }
                Held::Mapped(buf) => {
                    let Backing::Vram { alloc, .. } = &buf.backing else {
                        panic!("a mapped buffer was expected")
                    };
                    assert!(alloc.is_dedicated(), "a mapped buffer is a dedicated block");
                    t.dedicated += 1;
                    t.pooled_bytes += alloc.size();
                }
                Held::External(_) => t.outside_pool += 1,
            }
        }
        t
    }
}

/// What a backend holds before the script runs: its construction may open blocks, and on a
/// unified-memory device allocate some itself.
#[derive(Clone, Copy)]
struct Start {
    blocks: heapr_vulkan::BlockCounts,
    used_bytes: u64,
    outside_pool: u64,
}

impl Start {
    fn of(be: &VulkanBackend) -> Self {
        let (blocks, used_bytes) = be
            .shared
            .pool
            .inspect(|heap| (heap.backend().live_total(), heap.stats().used_bytes));
        Self {
            blocks,
            used_bytes,
            outside_pool: be
                .shared
                .raw_memory_allocations
                .load(std::sync::atomic::Ordering::Relaxed),
        }
    }
}

/// The memory types holding at least one shared block: each may keep one empty, and a type
/// that only ever held dedicated blocks (the mapped buffers') keeps none.
fn types_with_shared_blocks(heap: &Heap<VkBackend, BlockPolicy>) -> usize {
    heap.types()
        .filter(|&ty| heap.type_stats(ty).shared_blocks > 0)
        .count()
}

/// The count the KV check reads (`device_memory_allocations`) against what the script's live
/// buffers account for, which is computed from the buffers and not read from the heap:
///
/// - the memory the backend made outside the pool is the script's live external buffers, so a
///   drop that forgets its `raw_memory_allocations` decrement leaves it high, and a mapped
///   buffer counted there as well as in the heap leaves it high too;
/// - the adapter's dedicated and personal blocks are the script's live buffers of those kinds,
///   mapped ones among the dedicated, so a free that leaves a block alive leaves them high;
/// - the heap's allocated bytes are the sizes of the script's live pooled and mapped buffers,
///   so a shared range that is never freed leaves them high;
/// - each live shared range lies in one block, and a type that holds shared blocks keeps at
///   most one empty one;
/// - the count is the adapter's live blocks plus the outside-the-pool count.
fn assert_count_is_exact(be: &VulkanBackend, start: Start, tally: &Tally, when: &str) {
    let outside = be
        .shared
        .raw_memory_allocations
        .load(std::sync::atomic::Ordering::Relaxed);
    assert_eq!(
        outside,
        start.outside_pool + tally.outside_pool,
        "{when}: memory made outside the pool against the script's live external \
         buffers"
    );
    let (adapter, stats, types) = be.shared.pool.inspect(|heap| {
        (
            heap.backend().live_total(),
            heap.stats(),
            types_with_shared_blocks(heap),
        )
    });
    assert_eq!(
        be.device_memory_allocations(),
        adapter.total() as u64 + outside,
        "{when}: the count the KV check reads against the adapter's live VkDeviceMemory"
    );
    assert_eq!(
        adapter.dedicated,
        start.blocks.dedicated + tally.dedicated,
        "{when}: dedicated blocks against the script's live dedicated buffers"
    );
    assert_eq!(
        adapter.personal,
        start.blocks.personal + tally.personal,
        "{when}: personal blocks against the script's live personal buffers"
    );
    assert_eq!(
        stats.used_bytes,
        start.used_bytes + tally.pooled_bytes,
        "{when}: the heap's allocated bytes against the script's live pooled and mapped \
         buffers"
    );
    assert!(
        adapter.shared <= start.blocks.shared + tally.shared + types,
        "{when}: {} shared blocks for {} live ranges in {types} types with shared blocks",
        adapter.shared,
        tally.shared
    );
    assert!(
        tally.shared == 0 || adapter.shared > 0,
        "{when}: {} live ranges and no shared block",
        tally.shared
    );
    assert_pool_consistent(be, when);
}

/// After a seeded script of allocations and frees of every kind (shared ranges, personal and
/// dedicated blocks in every location, a mapped block in a memory type the backend chose, and
/// a P2P export where the device has the extension), the count the KV check reads is what the
/// script's own
/// tally of its live buffers says at every step (`assert_count_is_exact`), and once everything
/// is freed no block but a type's retained empty one is left.
///
/// To see it fail, break a free path: skip the `heap.free` of a dedicated allocation in
/// `Pool::free` (the dedicated count and the heap's bytes stay high), skip the
/// `raw_memory_allocations` decrement in `VkBuffer::drop`'s `External` arm (the
/// outside-the-pool count stays high), skip the pool free in its `Vram` arm (the dedicated
/// count stays high), or skip the heap free of a shared range (the heap's allocated bytes stay
/// high).
#[test]
#[ignore = "requires a Vulkan-capable GPU"]
fn the_allocation_count_is_the_live_blocks_after_a_random_script() {
    // Bytes the script holds at once: dedicated and personal blocks are the large ones.
    const LIVE_MAX_BYTES: u64 = 4 * DEDICATED_MIN;
    let sizes: [u64; 8] = [
        64 << 10,
        256 << 10,
        MIB,
        3 * MIB,
        5 * MIB,
        DEDICATED_MIN - MIB,
        DEDICATED_MIN,
        2 * MIB,
    ];
    let mut seen = [0usize; 5];
    let mut mapped_possible = false;
    let mut exports_possible = false;
    for seed in [0x5eed_u64, 0xa110c, 0xf4ee] {
        let be = VulkanBackend::new_with(Arc::new(test_config())).expect("VulkanBackend");
        let start = Start::of(&be);
        // The memory type the script's mapped allocations are made in, when a host-visible one
        // takes a buffer; the export is made where the device has the extension.
        let mapped_type = be.shared.pool.inspect(|heap| {
            memory_type_for(
                heap.backend().memory_properties(),
                Location::GpuToCpu,
                requirements_of(&be, MIB as usize).memory_type_bits,
            )
        });
        mapped_possible |= mapped_type.is_some();
        let exports = be.p2p_supported(crate::P2pHandleType::OpaqueFd);
        exports_possible |= exports;
        let mut rng = SplitMix64::new(seed);
        let mut live: Vec<(Held, u64)> = Vec::new();
        let mut live_bytes = 0u64;
        for step in 0..300 {
            let free = !live.is_empty() && (rng.below(100) < 45 || live_bytes > LIVE_MAX_BYTES);
            if free {
                let (held, bytes) = live.swap_remove(rng.below(live.len() as u64) as usize);
                drop(held);
                live_bytes -= bytes;
            } else {
                let roll = rng.below(12);
                let made = match (roll, mapped_type) {
                    (0, Some(ty)) => be
                        .alloc_host_mapped(MIB as usize, ty, false)
                        .map(|b| (Held::Mapped(b), MIB)),
                    (1, _) if exports => be
                        .p2p_export(MIB as usize, crate::P2pHandleType::OpaqueFd)
                        .map(|e| (Held::External(e), MIB)),
                    _ => {
                        let size = sizes[rng.below(sizes.len() as u64) as usize];
                        let location = [Location::GpuOnly, Location::CpuToGpu, Location::GpuToCpu]
                            [rng.below(3) as usize];
                        let force_dedicated = rng.below(8) == 0;
                        be.make_buf_ex(size as usize, location, "script", force_dedicated, false)
                            .map(|b| (Held::Pooled(b), size))
                    }
                };
                let (held, bytes) =
                    made.unwrap_or_else(|e| panic!("seed {seed:#x} step {step}: {e}"));
                live_bytes += bytes;
                live.push((held, bytes));
            }
            let tally = Tally::of(live.iter().map(|(h, _)| h));
            seen[0] += tally.dedicated;
            seen[1] += tally.personal;
            seen[2] += tally.shared;
            seen[3] += live
                .iter()
                .filter(|(h, _)| matches!(h, Held::Mapped(_)))
                .count();
            seen[4] += live
                .iter()
                .filter(|(h, _)| matches!(h, Held::External(_)))
                .count();
            assert_count_is_exact(&be, start, &tally, &format!("seed {seed:#x} step {step}"));
        }
        drop(live);
        assert_count_is_exact(
            &be,
            start,
            &Tally::default(),
            &format!("seed {seed:#x}, all freed"),
        );
        let left = be.shared.pool.blocks() - start.blocks.total() as u64;
        let types = be.shared.pool.inspect(types_with_shared_blocks) as u64;
        assert!(
            left <= types,
            "seed {seed:#x}: {left} blocks left past the start's, for {types} types with \
             shared blocks"
        );
    }
    assert!(
        seen[..3].iter().all(|&n| n > 0),
        "the script never held a buffer of every pooled kind: {seen:?}"
    );
    assert!(
        seen[3] > 0 || !mapped_possible,
        "the script never held a mapped block"
    );
    assert!(
        seen[4] > 0 || !exports_possible,
        "the script never held a P2P export"
    );
}

/// Each of the backend's mapped placements (`alloc_vram_mapped`) is one dedicated block of the
/// heap while it lives and none after its drop: the `INFR_KV_OVERFLOW` host KV buffer
/// (`alloc_kv_host`), the unified-memory spill (`MappedUse::Spill` in the overflow type, or in
/// any host-mappable type on a device without one) and a system-placed staging slot
/// (`alloc_host_mapped`). The count the KV check reads moves by exactly one, the memory made
/// outside the pool by none, and the host reaches the block through the buffer's mapping.
///
/// To see it fail, count the placement outside the pool as well (a `raw_memory_allocations`
/// increment in `alloc_vram_mapped`: the count moves by two), or skip the pool free in
/// `VkBuffer::drop`'s `Vram` arm (the count stays one high after the drop).
#[test]
#[ignore = "requires a Vulkan-capable GPU"]
fn a_mapped_placement_is_one_heap_block_until_it_drops() {
    let be = &VulkanBackend::new_with(Arc::new(test_config())).expect("VulkanBackend");
    let s = &be.shared;
    let outside = || {
        s.raw_memory_allocations
            .load(std::sync::atomic::Ordering::Relaxed)
    };
    let dedicated = || s.pool.inspect(|heap| heap.backend().live_total().dedicated);
    let size = MIB as usize;
    // The spill's memory type: `BufferClass::UmaSpill` on UMA, else any host-mappable type a
    // device-addressed buffer takes, so the path runs on a discrete card too.
    let spill_type = s
        .memory_plan
        .placement(crate::BufferClass::UmaSpill)
        .primary_type
        .or_else(|| {
            let ci = vk::BufferCreateInfo::default()
                .size(size as u64)
                .usage(crate::BUFFER_USAGE | vk::BufferUsageFlags::SHADER_DEVICE_ADDRESS)
                .sharing_mode(vk::SharingMode::EXCLUSIVE);
            // SAFETY: a test's own buffer on its live device, made from a local create info, never
            // bound or submitted.
            let buffer = unsafe { s.device.create_buffer(&ci, None) }.expect("create_buffer");
            // SAFETY: a test's own buffer on its live device, made from a local create info, never
            // bound or submitted.
            let bits = unsafe { s.device.get_buffer_memory_requirements(buffer) }.memory_type_bits;
            // SAFETY: a test's own buffer on its live device, made from a local create info, never
            // bound or submitted.
            unsafe { s.device.destroy_buffer(buffer, None) };
            be.find_memory_type(
                bits,
                vk::MemoryPropertyFlags::HOST_VISIBLE | vk::MemoryPropertyFlags::HOST_COHERENT,
            )
        });
    let spill = |ty: u32| {
        let ci = vk::BufferCreateInfo::default()
            .size(size as u64)
            .usage(crate::BUFFER_USAGE | vk::BufferUsageFlags::SHADER_DEVICE_ADDRESS)
            .sharing_mode(vk::SharingMode::EXCLUSIVE);
        // SAFETY: a test's own buffer on its live device, made from a local create info.
        let buffer = unsafe { s.device.create_buffer(&ci, None) }.expect("create_buffer");
        // SAFETY: a query on the buffer just made, on its live device.
        let req = unsafe { s.device.get_buffer_memory_requirements(buffer) };
        // SAFETY: `alloc_vram_mapped` failed, so the test's buffer is bound to nothing that lives.
        be.alloc_vram_mapped(buffer, size, &req, ty, crate::MappedUse::Spill, true, false)
            .inspect_err(|_| unsafe { s.device.destroy_buffer(buffer, None) })
    };
    type Make<'a> = Box<dyn Fn() -> infr_core::error::Result<VkBuffer> + 'a>;
    // Each case with the memory type it asks for, when the device has one.
    let cases: [(&str, Option<(u32, Make)>); 3] = [
        (
            "a host KV buffer",
            s.memory_plan
                .placement(crate::BufferClass::KvCacheHost)
                .primary_type
                .map(|ty| (ty, Box::new(|| be.alloc_kv_host(size)) as Make)),
        ),
        (
            "a unified-memory spill",
            spill_type.map(|ty| (ty, Box::new(move || spill(ty)) as Make)),
        ),
        (
            "a system-placed staging slot",
            be.system_ring_memory_type().map(|ty| {
                (
                    ty,
                    Box::new(move || be.alloc_host_mapped(size, ty, false)) as Make,
                )
            }),
        ),
    ];
    let mut ran = 0;
    for (name, case) in cases {
        let Some((ty, make)) = case else {
            infr_testkit::note_skip(&format_args!(
                "{name}: this device has no memory type for it"
            ));
            continue;
        };
        ran += 1;
        let before = (be.device_memory_allocations(), outside(), dedicated());
        let buf = make().unwrap_or_else(|e| panic!("{name}: {e}"));
        let Backing::Vram { alloc, ptr, .. } = &buf.backing else {
            panic!("{name}: a mapped buffer was expected");
        };
        assert!(alloc.is_dedicated(), "{name}: a dedicated block");
        assert_eq!(
            alloc.memory_type(),
            ty,
            "{name}: in exactly the memory type asked for"
        );
        assert_eq!(
            (be.device_memory_allocations(), outside(), dedicated()),
            (before.0 + 1, before.1, before.2 + 1),
            "{name}: one heap block, counted once, and nothing outside the pool"
        );
        // SAFETY: the buffer is `size` bytes of host-coherent memory mapped at `ptr`, which
        // nothing else touches while the test holds it.
        unsafe {
            std::ptr::write_bytes(*ptr, 0xa5, size);
            assert_eq!(
                *ptr.add(size - 1),
                0xa5,
                "{name}: written through the mapping"
            );
        }
        drop(buf);
        assert_eq!(
            (be.device_memory_allocations(), outside(), dedicated()),
            before,
            "{name}: its drop frees the block through the heap"
        );
        assert_pool_consistent(be, name);
    }
    assert!(ran > 0, "no mapped placement ran on this device");
}

/// A request the guard refuses leaves the heap as it was: no block made, the heap's stats, its
/// types and the adapter's live blocks unchanged, for each commitment the guard can be asked
/// about: a range of an open block, a block the request opens, a personal block and a dedicated
/// one. The guard records what it was asked, so each case is checked to be the kind it names
/// before its refusal is. Then the adapter's own refusal, of a request past its heap, which it
/// makes before the driver is asked, leaves a pool with no block.
///
/// A refused block the request opens is asked about twice, the schedule's block and then a
/// block the request's size (`allocate_fitted`), and both leave no block; every other kind of
/// refusal is asked once. The fit flag is clear after each.
///
/// The range of an open block is mandatory: the test holds a 1 MiB buffer first, so a block
/// is open, and the case fails if none has room. The block-opening and personal cases pick
/// their sizes from the heap as construction left it, and are skipped by name when none of
/// the candidates plans that kind (a block with more room than the largest candidate, say);
/// the CPU stub test `a_refused_request_leaves_the_heap_as_it_was` covers the personal and
/// new-block refusals on every run. The dedicated case always runs.
#[test]
#[ignore = "requires a Vulkan-capable GPU"]
fn a_refused_allocation_leaves_no_half_made_block() {
    let be = VulkanBackend::new_with(Arc::new(test_config())).expect("VulkanBackend");
    let s = &be.shared;
    // One open block of the type, so a small request has a block to be refused inside.
    let open = be
        .make_alloc(MIB as usize, BufferUsage::Activations)
        .expect("an open block");
    let books = || {
        s.pool.inspect(|heap| {
            let types: Vec<_> = heap.types().map(|ty| heap.type_stats(ty)).collect();
            (heap.stats(), types, heap.backend().live_total())
        })
    };
    let buffer_of = |size: u64| {
        let ci = vk::BufferCreateInfo::default()
            .size(size)
            .usage(crate::BUFFER_USAGE)
            .sharing_mode(vk::SharingMode::EXCLUSIVE);
        // SAFETY: a test's own buffer on its live device, made from a local create info, never
        // bound or submitted.
        let buffer = unsafe { s.device.create_buffer(&ci, None) }.expect("create_buffer");
        // SAFETY: a test's own buffer on its live device, made from a local create info, never
        // bound or submitted.
        let reqs = unsafe { s.device.get_buffer_memory_requirements(buffer) };
        (buffer, reqs)
    };
    // What the guard would be asked for a shared request of `size`, from the heap's own plan.
    let planned = |size: u64| {
        let (buffer, reqs) = buffer_of(size);
        // SAFETY: a test's own buffer on its live device, made from a local create info, never
        // bound or submitted.
        unsafe { s.device.destroy_buffer(buffer, None) };
        s.pool.inspect(|heap| {
            let ty = memory_type_for(
                heap.backend().memory_properties(),
                Location::GpuOnly,
                reqs.memory_type_bits,
            )
            .expect("a device-local type");
            let plan = heap
                .plan(&heapr::Request::<VkBackend>::shared(
                    ty,
                    reqs.size,
                    reqs.alignment,
                ))
                .expect("a well-formed request");
            charged(&plan, reqs.size, true)
        })
    };
    // A size, from `candidates`, whose commitment `wanted` accepts: it is read from the heap
    // as it is now, so the case is the kind it names whatever the backend opened already. A
    // heap none of them suits (a construction that left a block with more room than the
    // largest candidate, say) gives `None`, and the case is skipped by name.
    let size_where = |candidates: &[u64], wanted: fn(&Commit) -> bool| {
        candidates
            .iter()
            .copied()
            .find(|&size| wanted(&planned(size)))
    };
    type Asked = fn(&Commit) -> bool;
    let cases: [(&str, Option<u64>, bool, Asked, bool); 4] = [
        (
            "a range of an open block",
            Some(
                size_where(&[64 << 10, 256 << 10], |c| *c == Commit::InOpenBlock).expect(
                    "the 1 MiB buffer held first sits in an open block, so a 64 KiB request \
                     should land in it; no candidate planned InOpenBlock, so no open \
                     block has room",
                ),
            ),
            false,
            |c| *c == Commit::InOpenBlock,
            false,
        ),
        (
            "a block the request opens",
            size_where(
                &[3 * MIB, 6 * MIB, 12 * MIB, 24 * MIB],
                |c| matches!(c, Commit::NewBlock { block, request } if block > request),
            ),
            false,
            |c| matches!(c, Commit::NewBlock { block, request } if block > request),
            true,
        ),
        (
            "a personal block",
            size_where(
                &[DEDICATED_MIN - MIB, 24 * MIB, 16 * MIB, 12 * MIB, 9 * MIB],
                |c| matches!(c, Commit::Own(_)),
            ),
            false,
            |c| matches!(c, Commit::Own(_)),
            false,
        ),
        (
            "a dedicated block",
            Some(DEDICATED_MIN),
            true,
            |c| matches!(c, Commit::Own(bytes) if *bytes == DEDICATED_MIN),
            false,
        ),
    ];
    for (name, size, dedicated, is_asked, replanned) in cases {
        let Some(size) = size else {
            infr_testkit::note_skip(&format_args!(
                "{name}: no candidate size commits that on this heap now"
            ));
            continue;
        };
        let before = (books(), be.device_memory_allocations());
        let (buffer, reqs) = buffer_of(size);
        // SAFETY: `buffer` is unbound and destroyed below, after the request; `reqs.size` is
        // what the device reported for it.
        let dedicated = dedicated.then(|| unsafe { DedicatedBuffer::new(buffer, reqs.size) });
        let asked = std::cell::RefCell::new(Vec::new());
        let refused = s
            .pool
            .allocate(reqs, Location::GpuOnly, dedicated, true, |commit| {
                asked.borrow_mut().push(commit);
                Err(infr_core::error::backend("refused by the test"))
            });
        // SAFETY: the test's own buffer, bound to nothing: the request above was refused.
        unsafe { s.device.destroy_buffer(buffer, None) };
        let failed = refused.expect_err("a refusing guard stops the request");
        assert!(failed.error.to_string().contains("refused by the test"));
        let asked = asked.into_inner();
        // A refused block the request opens is asked about again as a block the request's size
        // (`allocate_fitted`); every other refusal is final at once.
        assert!(
            asked.len() == 1 + usize::from(replanned) && is_asked(&asked[0]),
            "{name} ({size} B): the guard was asked {asked:?}"
        );
        if replanned {
            assert_eq!(
                asked[1],
                Commit::NewBlock {
                    block: reqs.size,
                    request: reqs.size
                },
                "{name} ({size} B): the second ask is the request's own block"
            );
        }
        assert!(
            !s.pool
                .inspect(|heap| heap.policy().fit_request.load(Ordering::Relaxed)),
            "{name} ({size} B): the fit flag is left set"
        );
        assert_eq!(
            (books(), be.device_memory_allocations()),
            before,
            "{name} ({size} B): a refusal changed the heap"
        );
    }

    // The adapter's side of it: a request past its heap is refused by the adapter before the
    // driver is asked, and the pool it was made in holds no block.
    // SAFETY: a query on the test backend's own physical device.
    let mut props = unsafe {
        s.instance
            .get_physical_device_memory_properties(s.physical_device)
    };
    let ty =
        memory_type_for(&props, Location::GpuOnly, u32::MAX).expect("a device-local type") as usize;
    props.memory_heaps[props.memory_types[ty].heap_index as usize].size = 64 * MIB;
    // SAFETY: `be` outlives the pool; the device is the one `props` describe but for a heap's
    // size, which only makes the pool refuse more; no block is made, so nothing is freed.
    let small = unsafe {
        Pool::new(
            s.device.clone(),
            props,
            s.max_mem_alloc_size,
            be.block_sizing(),
            false,
        )
    };
    let (buffer, reqs) = buffer_of(96 * MIB);
    let reqs = vk::MemoryRequirements {
        memory_type_bits: 1 << ty,
        ..reqs
    };
    // SAFETY: as above.
    let dedicated = Some(unsafe { DedicatedBuffer::new(buffer, reqs.size) });
    let refused = small.allocate(reqs, Location::GpuOnly, dedicated, true, |_| Ok(()));
    // SAFETY: the test's own buffer, bound to nothing: the request above was refused.
    unsafe { s.device.destroy_buffer(buffer, None) };
    let failed = refused.expect_err("96 MiB is past a 64 MiB heap");
    assert!(!failed.retry, "freeing memory cannot grow a heap");
    assert_eq!(small.blocks(), 0, "the refusal made no block");
    drop(small);
    drop(open);
    assert_pool_consistent(&be, "after the refusals");
}

/// The pool's own count of the blocks it opens (`Pool::opens`), on a device: up one for a
/// request the heap plans into a new shared block, not at all for a range of an open block or
/// for a request the guard refuses, and up one for a dedicated block in an explicit memory
/// type (`Pool::allocate_in_type`).
///
/// To see it fail, skip `count_open` in `Pool::allocate` or `Pool::allocate_in_type`.
#[test]
#[ignore = "requires a Vulkan-capable GPU"]
fn the_pool_counts_the_blocks_it_opens() {
    let be = VulkanBackend::new_with(Arc::new(test_config())).expect("VulkanBackend");
    let pool = &be.shared.pool;
    let s = &be.shared;
    let plan_of = |reqs: vk::MemoryRequirements| {
        pool.inspect(|heap| {
            let ty = memory_type_for(
                heap.backend().memory_properties(),
                Location::GpuOnly,
                reqs.memory_type_bits,
            )
            .expect("a device-local type");
            heap.plan(&heapr::Request::<VkBackend>::shared(
                ty,
                reqs.size,
                reqs.alignment,
            ))
            .expect("a well-formed request")
        })
    };
    let allocate = |reqs| {
        pool.allocate(reqs, Location::GpuOnly, None, true, |_| Ok(()))
            .unwrap_or_else(|f| panic!("{}", f.error))
    };
    let mut held = Vec::new();

    // Fill the open blocks until a request plans a new one, counting nothing on the way.
    let mib = requirements_of(&be, MIB as usize);
    while plan_of(mib) == heapr::Commit::InOpenBlock {
        let before = pool.opens();
        held.push(allocate(mib));
        assert_eq!(
            pool.opens(),
            before,
            "a range of an open block opens nothing"
        );
        assert!(held.len() < 1024, "the open blocks never filled");
    }
    assert!(
        matches!(plan_of(mib), heapr::Commit::NewBlock { .. }),
        "{:?}",
        plan_of(mib)
    );
    let before = pool.opens();
    held.push(allocate(mib));
    assert_eq!(pool.opens(), before + 1, "a new shared block");

    let small = requirements_of(&be, 64 << 10);
    assert_eq!(plan_of(small), heapr::Commit::InOpenBlock);
    let before = pool.opens();
    held.push(allocate(small));
    assert_eq!(pool.opens(), before, "a range of the block just opened");

    let ci = vk::BufferCreateInfo::default()
        .size(MIB)
        .usage(crate::BUFFER_USAGE)
        .sharing_mode(vk::SharingMode::EXCLUSIVE);
    // SAFETY: a test's own buffer on its live device, made from a local create info, never bound or
    // submitted.
    let buffer = unsafe { s.device.create_buffer(&ci, None) }.expect("create_buffer");
    // SAFETY: a test's own buffer on its live device, made from a local create info, never bound or
    // submitted.
    let reqs = unsafe { s.device.get_buffer_memory_requirements(buffer) };
    let ty = pool
        .inspect(|heap| {
            memory_type_for(
                heap.backend().memory_properties(),
                Location::GpuOnly,
                reqs.memory_type_bits,
            )
        })
        .expect("a device-local type");
    // A dedicated request plans a block of its own whatever is open: refused, it opens none.
    let before = pool.opens();
    // SAFETY: `buffer` is unbound and destroyed below; `reqs.size` is what the device reported
    // for it.
    let dedicated = Some(unsafe { DedicatedBuffer::new(buffer, reqs.size) });
    let refused = pool.allocate(reqs, Location::GpuOnly, dedicated, true, |commit| {
        assert!(matches!(commit, Commit::Own(_)), "{commit:?}");
        Err(infr_core::error::backend("refused by the test"))
    });
    assert!(refused.is_err());
    assert_eq!(pool.opens(), before, "a refused request opens nothing");

    let before = pool.opens();
    // SAFETY: `buffer` is unbound and destroyed below, after its allocation is freed;
    // `reqs.size` is what the device reported for it.
    let dedicated = unsafe { DedicatedBuffer::new(buffer, reqs.size) };
    let explicit = pool
        .allocate_in_type(reqs, ty, dedicated, MemKind::Mapped)
        .expect("a dedicated block in an explicit type");
    assert_eq!(pool.opens(), before + 1, "a block in an explicit type");
    pool.free(explicit);
    // SAFETY: the test's own buffer, never bound; the allocation that named it is freed.
    unsafe { s.device.destroy_buffer(buffer, None) };

    for a in held {
        pool.free(a);
    }
    assert_pool_consistent(&be, "after the opens test");
}

/// The MX550's staging ring, on a device that has not got its BAR: a slot bigger than the
/// host-visible device-local heap lands in system memory, and one that fits stays in the BAR,
/// as `staging_vram_cap_from` and `staging_vram_bytes_from` price them. The device's own BAR
/// heap is claimed to be 64 MiB to the pool (a smaller heap only makes it refuse more).
#[test]
#[ignore = "requires a Vulkan-capable GPU"]
fn a_ring_slot_larger_than_the_bar_lands_in_host_ram() {
    let be = VulkanBackend::new_with(Arc::new(test_config())).expect("VulkanBackend");
    let s = &be.shared;
    // SAFETY: a query on the test backend's own physical device.
    let mut props = unsafe {
        s.instance
            .get_physical_device_memory_properties(s.physical_device)
    };
    let bar =
        memory_type_for(&props, Location::CpuToGpu, u32::MAX).expect("a staging type") as usize;
    if s.caps.unified_memory
        || !props.memory_types[bar]
            .property_flags
            .contains(vk::MemoryPropertyFlags::DEVICE_LOCAL)
    {
        infr_testkit::note_skip(&"no separate device-local host-visible type on this device");
        return;
    }
    props.memory_heaps[props.memory_types[bar].heap_index as usize].size = 64 * MIB;
    let types: Vec<(vk::MemoryPropertyFlags, u64)> = (0..props.memory_type_count as usize)
        .map(|t| {
            let ty = props.memory_types[t];
            (
                ty.property_flags,
                props.memory_heaps[ty.heap_index as usize].size,
            )
        })
        .collect();
    let cap = crate::staging_vram_cap_from(false, &types);
    assert_eq!(cap, 64 * MIB, "the mirror names the BAR's heap");
    // SAFETY: `be` outlives the pool; the device is the one `props` describe but for the BAR
    // heap's size, which only makes the pool refuse more; the pool is dropped with this
    // function, after every allocation is freed, and nothing is submitted on the device.
    let pool = unsafe {
        Pool::new(
            s.device.clone(),
            props,
            s.max_mem_alloc_size,
            be.block_sizing(),
            false,
        )
    };
    // The ring's slots are buffers of `RING_SLOT_BYTES`, a dedicated block each (the same
    // size `make_buf_ex` gives a block of its own), so those go through `DedicatedBuffer`; the
    // 2 MiB one is a shared range of the BAR's first block, `MIN_HOST_BLOCK`, which the 64 MiB
    // heap does not cap.
    let make = |size: u64, dedicated: bool| {
        let device = &s.device;
        let ci = vk::BufferCreateInfo::default()
            .size(size)
            .usage(crate::BUFFER_USAGE)
            .sharing_mode(vk::SharingMode::EXCLUSIVE);
        // SAFETY: a test's own buffer on its live device, made from a local create info, never
        // bound or submitted.
        let buffer = unsafe { device.create_buffer(&ci, None) }.expect("create_buffer");
        // SAFETY: a test's own buffer on its live device, made from a local create info, never
        // bound or submitted.
        let reqs = unsafe { device.get_buffer_memory_requirements(buffer) };
        // SAFETY: `buffer` is this request's, unbound, and destroyed below after the free;
        // `reqs.size` is what the device reported for it.
        let dedicated = dedicated.then(|| unsafe { DedicatedBuffer::new(buffer, reqs.size) });
        let alloc = pool.allocate(reqs, Location::CpuToGpu, dedicated, false, |_| Ok(()));
        (buffer, reqs.size, alloc)
    };
    for (size, dedicated, in_bar) in [
        (2 * MIB, false, true),
        (32 * MIB, true, true),
        (48 * MIB, true, true),
        (96 * MIB, true, false),
        (256 * MIB, true, false),
    ] {
        let (buffer, got, alloc) = make(size, dedicated);
        let alloc = alloc.unwrap_or_else(|f| panic!("a {size} B staging slot: {}", f.error));
        assert_eq!(
            alloc.kind(),
            if dedicated {
                AllocationKind::Dedicated
            } else {
                AllocationKind::Shared
            },
            "a {size} B slot is placed as the comment names"
        );
        if !dedicated {
            assert_eq!(
                pool.inspect(|heap| heap.block(&alloc).size()),
                MIN_HOST_BLOCK,
                "a {size} B range is in the BAR's first block, which its heap does not cap"
            );
        }
        assert_eq!(
            alloc.memory_type() as usize == bar,
            in_bar,
            "a {size} B slot in memory type {}",
            alloc.memory_type()
        );
        assert!(
            host_mappable(pool.memory_flags(&alloc)),
            "a slot the host fills is host-visible and coherent"
        );
        assert_eq!(
            crate::staging_vram_bytes_from(cap, got) == got,
            in_bar,
            "the mirror prices a {size} B slot as the pool places it"
        );
        pool.free(alloc);
        // SAFETY: the test's own buffer, whose memory was freed above; nothing was submitted with
        // it.
        unsafe { s.device.destroy_buffer(buffer, None) };
    }
}

/// Every kind of block carries the device-address memory flag: a `SHADER_DEVICE_ADDRESS`
/// buffer bound into a shared range, a personal block, a dedicated block, and a host-visible
/// shared range gets an address the driver can hand a shader, and two ranges of one block lie
/// as far apart as their offsets. Whether the flag was really on the block is the validation
/// layer's to say (VUID-vkBindBufferMemory-bufferDeviceAddress-03339, an error at the bind),
/// which a driver that never needs it does not check; the integration test
/// `device_address_blocks` runs under the layer and fails on it, and this one only
/// checks the addresses and the mapped pointers a driver gives. (A manual run with
/// `VK_INSTANCE_LAYERS=VK_LAYER_KHRONOS_validation` names a missing flag too.)
#[test]
#[ignore = "requires a Vulkan-capable GPU"]
fn every_kind_of_block_gives_a_device_address() {
    let be = VulkanBackend::new_with(Arc::new(test_config())).expect("VulkanBackend");
    let make = |size: u64, location, force_dedicated| {
        be.make_buf_ex(size as usize, location, "addr", force_dedicated, true)
            .expect("a device-address buffer")
    };
    let kind_of = |buf: &VkBuffer| match &buf.backing {
        Backing::Pooled(a, _) => (a.kind(), a.offset(), be.shared.pool.memory(a)),
        _ => panic!("a pooled buffer was expected"),
    };
    let addr = |buf: &VkBuffer| buf.own_addr.expect("queried at allocation");

    let a = make(MIB, Location::GpuOnly, false);
    let b = make(MIB, Location::GpuOnly, false);
    let personal = make(DEDICATED_MIN - MIB, Location::GpuOnly, false);
    let dedicated = make(DEDICATED_MIN, Location::GpuOnly, true);
    let host = make(MIB, Location::CpuToGpu, false);
    let kinds: Vec<_> = [&a, &personal, &dedicated, &host]
        .iter()
        .map(|b| kind_of(b).0)
        .collect();
    assert_eq!(
        kinds,
        [
            AllocationKind::Shared,
            AllocationKind::Personal,
            AllocationKind::Dedicated,
            AllocationKind::Shared
        ]
    );
    for buf in [&a, &b, &personal, &dedicated, &host] {
        assert_ne!(addr(buf), 0, "an address for every block");
    }
    let (_, offset_a, memory_a) = kind_of(&a);
    let (_, offset_b, memory_b) = kind_of(&b);
    assert_eq!(memory_a, memory_b, "two small buffers share a block");
    assert_eq!(
        addr(&b).wrapping_sub(addr(&a)),
        offset_b.wrapping_sub(offset_a),
        "two ranges of one block are as far apart as their offsets"
    );

    // The pointer a buffer was given at allocation is the pool's own mapping of its range,
    // for every kind of block, and only a host-visible type has one.
    for buf in [&a, &b, &personal, &dedicated, &host] {
        let Backing::Pooled(alloc, _) = &buf.backing else {
            unreachable!("checked above")
        };
        let want = host_mappable(be.shared.pool.memory_flags(alloc))
            .then(|| be.shared.pool.mapped_ptr(alloc))
            .flatten();
        assert_eq!(buf.mapped_ptr(), want, "{:?}", alloc.kind());
    }
    assert!(host.mapped_ptr().is_some(), "a CpuToGpu range is mapped");
}

/// The cost of one pooled allocate-and-free cycle, for the A/B of a change to the pool's
/// bookkeeping (docs/backlog/pooled-block-charge-left.md): `CYCLES` cycles of `make_alloc` and
/// drop of a `SIZE` buffer with `LIVE` pooled buffers held, `ROUNDS` times, printing each round's
/// ns per cycle and their median. A cycle is the whole of it: the buffer's create, memory bind
/// and destroy, and the pool's allocate and free. A timing, not a check: it asserts that the
/// buffers came from the pool and that no
/// round opened or destroyed a block, and that the heap plans each cycle into an open block, since
/// a cycle that opens a block and frees it leaves the count where it was while it pays a
/// `vkAllocateMemory` and `vkFreeMemory`. Run it in a release build under `gatr perf`, and
/// alternate the two builds.
#[test]
#[ignore = "requires a Vulkan-capable GPU; a timing, run under gatr perf"]
fn pooled_allocate_and_free_cycle_time() {
    const SIZE: usize = 256 << 10;
    const LIVE: usize = 300;
    const CYCLES: usize = 2000;
    const ROUNDS: usize = 7;
    let be = VulkanBackend::new_with(Arc::new(test_config())).expect("VulkanBackend");
    let held: Vec<_> = (0..LIVE)
        .map(|_| be.make_alloc(SIZE, BufferUsage::Activations).expect("held"))
        .collect();
    let mut rounds: Vec<f64> = (0..ROUNDS)
        .map(|_| {
            // Each cycle frees what it took, so what the heap plans for one holds for the
            // round: a plan that opened a block would put a `vkAllocateMemory` and
            // `vkFreeMemory` in every cycle, which the block count at the end of the round
            // could not show.
            assert_eq!(
                commit_of(&be, SIZE, BufferUsage::Activations),
                Commit::InOpenBlock,
                "a cycle would open a block"
            );
            let blocks = be.shared.pool.blocks();
            let start = std::time::Instant::now();
            for _ in 0..CYCLES {
                let buf = be
                    .make_alloc(SIZE, BufferUsage::Activations)
                    .expect("cycle");
                assert!(matches!(buf.backing, Backing::Pooled(..)), "from the pool");
                drop(buf);
            }
            let ns = start.elapsed().as_nanos() as f64 / CYCLES as f64;
            assert_eq!(
                be.shared.pool.blocks(),
                blocks,
                "a round opened or destroyed a block"
            );
            ns
        })
        .collect();
    eprintln!("pooled cycle ns per cycle, rounds: {rounds:.1?}");
    rounds.sort_by(f64::total_cmp);
    eprintln!(
        "pooled cycle ns per cycle, median of {ROUNDS}: {:.1}",
        rounds[ROUNDS / 2]
    );
    drop(held);
}

/// A dropped activation buffer is freed to the pool.
#[test]
#[ignore = "requires a Vulkan-capable GPU"]
fn a_dropped_buffer_is_freed_to_the_pool() {
    let be = VulkanBackend::new_with(Arc::new(test_config())).expect("VulkanBackend");
    let used0 = device_used(&be);
    let buf = be
        .make_alloc(1 << 14, BufferUsage::Activations)
        .expect("alloc");
    assert!(device_used(&be) > used0);
    drop(buf);
    assert_eq!(device_used(&be), used0, "freed, not held");
}

/// The tests' configuration with `memory.retain_mib` at `retain_mib` and `memory.placement`
/// pinned to `device_local` so the empty-block and UMA-spill tests exercise device-local blocks
/// regardless of any user-configured `memory.placement=system` override or device defaults.
fn retaining_config(retain_mib: u32) -> Config {
    let mut cfg = test_config();
    cfg.kernels
        .vulkan
        .tune
        .pin("memory.retain_mib", &retain_mib.to_string());
    cfg.kernels
        .vulkan
        .tune
        .pin("memory.placement", "device_local");
    cfg
}

/// The memory type a pooled `GpuOnly` buffer of `size` bytes lands in.
fn device_type_of(be: &VulkanBackend, size: usize) -> u32 {
    let req = requirements_of(be, size);
    be.shared
        .pool
        .inspect(|heap| {
            memory_type_for(
                heap.backend().memory_properties(),
                Location::GpuOnly,
                req.memory_type_bits,
            )
        })
        .expect("a device-local type takes the buffer")
}

/// Allocate pooled `Activations` buffers of [`REQUEST`] bytes until the next one would open a
/// shared block of at least [`DEDICATED_MIN`], and return them with that block's size.
fn fill_blocks(be: &VulkanBackend) -> (Vec<Box<dyn Buffer>>, u64) {
    let mut live = Vec::new();
    loop {
        match commit_of(be, REQUEST as usize, BufferUsage::Activations) {
            Commit::NewBlock { block, .. } if block >= DEDICATED_MIN => return (live, block),
            Commit::NewBlock { .. } | Commit::InOpenBlock => live.push(
                be.alloc(REQUEST as usize, BufferUsage::Activations)
                    .expect("pooled buffer"),
            ),
            other => panic!("a pooled request charged {other:?}"),
        }
        assert!(live.len() < 1000, "the blocks never filled");
    }
}

/// The room the guard itself sees right now, without the empty blocks `alloc_room` subtracts:
/// one reading, as one admission decision takes.
fn room_now(be: &VulkanBackend) -> u64 {
    crate::vram_info(&be.shared, true).alloc_room()
}

/// [`room_now`], settled.
fn guard_room(be: &VulkanBackend) -> u64 {
    infr_testkit::settle::settled("the guard's room", || room_now(be))
}

/// How many times [`Room::place`] sizes a filler on a fresh reading before it gives up.
const PLACE_TRIES: usize = 6;

/// A step's precondition: the guard's room sits inside `window`, the room the step is about.
///
/// On unified memory the room is the live driver budget, which moves with system memory by
/// more than a step's margin, so no reading taken earlier decides what the guard sees later.
/// The step takes a reading before and after each guarded action instead ([`Room::read`]),
/// and a failed expectation ([`Room::ensure`]) is a failure while every reading is inside the
/// window, and a skipped step once one is not: the room demonstrably left what the step is
/// about. A reading is never taken after an action that moves the room itself (a block it
/// opens, kept blocks it trims), since that reading leaves the window on a code path that
/// works and on one that does not alike.
struct Room<'a> {
    be: &'a VulkanBackend,
    window: std::ops::Range<u64>,
    seen: Vec<u64>,
}

impl<'a> Room<'a> {
    /// Take all but the window's middle of `be`'s room with one allocation of its own, so the
    /// room lands inside `window` with half its width to either side, and return that filler
    /// with the precondition, whose readings start with the settled one taken after the
    /// filler.
    ///
    /// The room is settled and read again before each sizing; a filler the room would not
    /// leave inside `window` is not allocated, and the sizing is done again, up to
    /// [`PLACE_TRIES`] times. A filler is a block of its own, so dropping one frees it and
    /// leaves the kept blocks as they were: one that leaves the settled room
    /// outside `window` is dropped and the next is sized again, corrected by the misses so
    /// far, since a driver may account for an allocation by more or less than its size. A
    /// downward miss is made up by aiming the leftover at the window's middle plus the
    /// miss. An upward one (the driver charged less than the filler's size) is made up by a
    /// filler that leaves less than the middle, down to two margins above the window's
    /// start, one of them slack for the room to fall before the sizing is rejected: the
    /// guard decides on the size, so a filler that leaves the margin is admitted
    /// whatever the driver charges for it. That holds for any size of upward miss.
    ///
    /// What ends the step, `None` with the readings printed under `step`:
    /// - the room would not hold still, or a filler would be too small to be an allocation
    ///   of its own;
    /// - the miss cannot be made up. After an upward miss the room is predicted at the
    ///   leftover plus the misses so far, and the smallest leftover aimed at is two margins
    ///   above the window's start, so a miss of the window's width less two margins or more
    ///   ends the step, whichever window it is;
    /// - what cannot be put back: a filler goes through the guard like any buffer, and a
    ///   refusal trims the kept blocks before it retries, which destroys what the step is
    ///   about. So the guard refusing a filler, or a filler or its drop changing the empty
    ///   device-local bytes.
    fn place(
        be: &'a VulkanBackend,
        window: std::ops::Range<u64>,
        step: &str,
    ) -> Option<(crate::VkBuffer, Self)> {
        let aim = window.start + (window.end - window.start) / 2;
        let mut before = Vec::new();
        // Each missed filler's predicted leftover, the room read right after it, and the
        // room settled after it: a reading that lags shows as a gap between the last two.
        let mut missed = Vec::new();
        let mut correction = 0i64;
        // The tries that allocated nothing, the room having moved since the sizing.
        let mut rejected = 0;
        // What an upward miss's filler leaves above the window's start at least: the
        // guard's slack against the room moving down between its reading and the
        // allocation's, at most half the window so that a narrow window keeps an aim.
        let margin = MIB.min(aim - window.start);
        let why = 'tries: {
            for _ in 0..PLACE_TRIES {
                let room = guard_room(be);
                let target = if correction > 0 {
                    aim.saturating_add_signed(-correction)
                        .max(window.start + 2 * margin)
                } else {
                    aim.saturating_add_signed(-correction)
                };
                if correction > 0 && target.saturating_add_signed(correction) >= window.end {
                    break 'tries format!(
                        "the room after a filler reads above the window by more than a \
                         filler can make up (misses so far {correction} B, the least \
                         leftover {target} B)"
                    );
                }
                let filler = room.saturating_sub(target);
                if filler < DEDICATED_MIN {
                    assert!(
                        correction != 0,
                        "the filler ({filler} B of {room} B of room) must be an allocation \
                         of its own"
                    );
                    break 'tries format!(
                        "a filler of {filler} B, corrected by the misses so far \
                         ({correction} B), is too small to be an allocation of its own"
                    );
                }
                let now = room_now(be);
                before.extend([room, now]);
                // A filler leaving less than the window's start (the margin above it, after
                // an upward miss) may be refused by the guard whatever the driver charges
                // for it, and a refusal trims the kept blocks: the room moved down since the
                // sizing, so it is sized again.
                let least = if correction > 0 {
                    window.start + margin
                } else {
                    window.start
                };
                let raw = now.checked_sub(filler).filter(|left| *left >= least);
                let Some(predicted) = raw
                    .and_then(|left| left.checked_add_signed(correction))
                    .filter(|left| window.contains(left))
                else {
                    rejected += 1;
                    continue;
                };
                let kept = be.shared.pool.empty_bytes();
                let Ok(buf) = be.make_alloc(filler as usize, BufferUsage::Activations) else {
                    break 'tries "the guard refused the filler".to_string();
                };
                let right_after = room_now(be);
                let after = guard_room(be);
                if be.shared.pool.empty_bytes() != kept {
                    break 'tries "the filler took the kept blocks' memory".to_string();
                }
                if !window.contains(&after) {
                    missed.push((predicted, right_after, after));
                    drop(buf);
                    if be.shared.pool.empty_bytes() != kept {
                        break 'tries "dropping a filler changed the kept blocks".to_string();
                    }
                    correction += after as i64 - predicted as i64;
                    continue;
                }
                return Some((
                    buf,
                    Room {
                        be,
                        window,
                        seen: vec![after],
                    },
                ));
            }
            if missed.is_empty() {
                format!("the room would not hold still ({rejected} sizings rejected)")
            } else {
                format!(
                    "the room after a filler stayed outside the window through every \
                     correction (misses so far {correction} B, {rejected} sizings \
                     rejected after the room moved)"
                )
            }
        };
        infr_testkit::note_skip(&format_args!(
            "{step}: {why}, for {window:?}, readings before the filler {before:?}, \
             (predicted leftover, room right after, room settled after) of each filler \
             {missed:?}"
        ));
        None
    }

    /// Take a reading of the room.
    fn read(&mut self) {
        self.seen.push(room_now(self.be));
    }

    /// The room left the window in some reading.
    fn moved(&self) -> bool {
        self.seen.iter().any(|room| !self.window.contains(room))
    }

    /// `step`'s expectation `ok`. Whether the step goes on: it does when `ok`; when not, a
    /// room that stayed in the window makes it a failure, and one that left it a skip.
    fn ensure(&self, ok: bool, step: &str) -> bool {
        ok || self.failed(step)
    }

    /// [`ensure`](Self::ensure) of an expectation already known false: always `false`, or a
    /// panic.
    fn failed(&self, step: &str) -> bool {
        assert!(
            self.moved(),
            "{step}: with the room inside {:?} in every reading {:?}",
            self.window,
            self.seen
        );
        self.skipped(step);
        false
    }

    /// Print that `step` is skipped, with the readings and the margin they overran.
    fn skipped(&self, step: &str) {
        infr_testkit::note_skip(&format_args!(
            "{step}: the room left {:?} (a margin of {} B either side of its middle), \
             readings {:?}",
            self.window,
            (self.window.end - self.window.start) / 2,
            self.seen
        ));
    }
}

/// The guard counts the kept empty blocks as used. A request whose block fits the room only
/// once they are destroyed has the refusal trim them (`Pool::release`) and the retry fits.
/// Leave out the trim and the second step here is refused outright.
#[test]
#[ignore = "requires a Vulkan-capable GPU"]
fn a_guard_refusal_trims_the_kept_blocks_and_then_succeeds() {
    the_refusal_trims_the_kept_blocks();
}

/// The kept blocks `memory.retain_mib` keeps are trimmed on a refusal and the retry fits.
fn the_refusal_trims_the_kept_blocks() {
    let Some(be) = limited_with(4 * MAX_DEVICE_BLOCK, retaining_config(1024)) else {
        return;
    };
    let ty = device_type_of(&be, REQUEST as usize);
    let (live, block) = fill_blocks(&be);
    assert_eq!(
        block, DEDICATED_MIN,
        "the first block past the pooled sizes"
    );
    drop(live);
    let kept = be
        .shared
        .pool
        .inspect(|heap| heap.type_stats(ty).empty_blocks);
    assert!(
        kept > 1,
        "memory.retain_mib keeps the emptied blocks, not only the last: {kept}"
    );
    // The smallest pooled size (below `DEDICATED_MIN`, in MiB steps) no open block has room
    // for, so it opens a block: the kept blocks are empty, so it is bigger than the largest.
    let opens_block = |size: u64| {
        matches!(
            commit_of(&be, size as usize, BufferUsage::Activations),
            Commit::NewBlock { block: b, .. } if b == block
        )
    };
    let mut size = DEDICATED_MIN - MIB;
    assert!(
        opens_block(size),
        "a {size} B request opens the {block} B block"
    );
    while opens_block(size - MIB) {
        size -= MIB;
    }
    assert!(
        block - size >= 4 * MIB,
        "room enough between the request ({size} B) and its block ({block} B) to place the \
         limit in"
    );
    let own = requirements_of(&be, size as usize).size;

    // The first buffer is held to the end, so no block it leaves behind has room for the
    // request of the step below.
    let (_first, intact) =
        the_request_block_fits_and_the_kept_blocks_stay(&be, ty, size, own, block);
    // The kept blocks are what the step below trims, and a refusal that trims them cannot be
    // undone: a step above that lost them leaves the step below nothing to test.
    if !intact {
        infr_testkit::note_skip(
            &"the kept blocks were trimmed before the next step placed its room",
        );
        return;
    }
    the_kept_blocks_are_trimmed_when_not_even_the_request_block_fits(&be, ty, size, own);
}

/// Room for the request and not for its block, with the blocks kept: the pool opens a block
/// the request's size and the kept blocks stay. The buffer it opened, if the step got that
/// far, which the caller keeps alive whether or not the step ended there: freed, its block
/// would be kept empty and take the place of the one the next step needs absent. And whether
/// the kept blocks are all still there on return, on every path: a step skipped before it
/// allocates leaves them as it found them, and one where a refusal trimmed them (the
/// filler's, which [`Room::place`] detects, or the request's own) reports that.
///
/// The assert that reads no room is the kept blocks existing before anything is placed.
fn the_request_block_fits_and_the_kept_blocks_stay(
    be: &VulkanBackend,
    ty: u32,
    size: u64,
    own: u64,
    block: u64,
) -> (Option<crate::VkBuffer>, bool) {
    let kept_bytes = be.shared.pool.inspect(|heap| heap.empty_bytes(ty));
    assert!(kept_bytes > 0);
    let kept_still = || be.shared.pool.inspect(|heap| heap.empty_bytes(ty)) == kept_bytes;
    let step = "room for the request and not for its block, with the blocks kept";
    let Some((_filler, mut room)) = Room::place(be, own..block, step) else {
        return (None, kept_still());
    };
    let want = commit_of(be, size as usize, BufferUsage::Activations);
    room.read();
    let refused = be.check_vram_commit(want).is_err();
    room.read();
    if !room.ensure(
        refused,
        &format!("with the kept blocks counted as used the guard refuses {want:?}"),
    ) {
        return (None, kept_still());
    }
    // The block the request's size fits the room, so the kept blocks stay.
    let Ok(first) = be.make_alloc(size as usize, BufferUsage::Activations) else {
        room.failed("the pool opens a block the request's size, which fits");
        return (None, kept_still());
    };
    let intact = kept_still();
    room.ensure(intact, "the kept blocks were not trimmed");
    (Some(first), intact)
}

/// Room for less than the request, with the blocks kept: its own block is refused too, and
/// the refusal trims the kept blocks.
///
/// Runs only with the kept blocks still there, and with the step above's buffer, if it made
/// one, still held, so the assert that reads no room (the request opens a block, as it did
/// before anything was placed) holds on correct code whatever the room does.
fn the_kept_blocks_are_trimmed_when_not_even_the_request_block_fits(
    be: &VulkanBackend,
    ty: u32,
    size: u64,
    own: u64,
) {
    let step = "room for less than the request, with the blocks kept";
    let Some((_filler, mut room)) = Room::place(be, 0..own, step) else {
        return;
    };
    let want = commit_of(be, size as usize, BufferUsage::Activations);
    assert!(
        matches!(want, Commit::NewBlock { .. }),
        "no open block has room for a second {size} B request: {want:?}"
    );
    let blocks = reported_blocks(be);
    room.read();
    let Ok(buf) = be.make_alloc(size as usize, BufferUsage::Activations) else {
        room.failed("the refusal trims the kept blocks and the retry fits");
        return;
    };
    if !room.ensure(
        be.shared.pool.inspect(|heap| heap.empty_bytes(ty)) == 0,
        "the kept blocks were trimmed",
    ) || !room.ensure(
        reported_blocks(be) < blocks,
        "the trim destroyed more blocks than the retry opened",
    ) {
        return;
    }
    assert_pool_consistent(be, "after the guard trimmed the kept blocks");
    drop(buf);
}

/// Open shared blocks with pooled `GpuOnly` buffers that are not activations, the last one of at
/// least [`DEDICATED_MIN`], and free them again, so the blocks `memory.retain_mib` keeps are
/// left empty. Returns the device-local empty bytes then.
fn keep_empty_blocks(be: &VulkanBackend) -> u64 {
    let (mut live, _) = fill_blocks_unheld(be);
    live.push(opening_buffer(be));
    drop(live);
    let empty = be.shared.pool.empty_bytes();
    assert!(empty > 0, "the emptied blocks are kept");
    empty
}

/// A pooled `GpuOnly` buffer just below [`DEDICATED_MIN`], which no block [`fill_blocks`]
/// leaves open has room for, so it opens a block of its own size or more; no activation tally.
fn opening_buffer(be: &VulkanBackend) -> crate::VkBuffer {
    let opens = be.shared.pool.opens();
    let buf = be
        .make_buf_ex(
            (DEDICATED_MIN - MIB) as usize,
            Location::GpuOnly,
            "test",
            false,
            false,
        )
        .expect("pooled buffer");
    assert_eq!(be.shared.pool.opens(), opens + 1, "it opened a block");
    buf
}

/// [`fill_blocks`] with buffers allocated by `make_buf_ex`, without `make_alloc`'s activation
/// tally.
fn fill_blocks_unheld(be: &VulkanBackend) -> (Vec<crate::VkBuffer>, u64) {
    let mut live = Vec::new();
    loop {
        match commit_of(be, REQUEST as usize, BufferUsage::Activations) {
            Commit::NewBlock { block, .. } if block >= DEDICATED_MIN => return (live, block),
            Commit::NewBlock { .. } | Commit::InOpenBlock => live.push(
                be.make_buf_ex(REQUEST as usize, Location::GpuOnly, "test", false, false)
                    .expect("pooled buffer"),
            ),
            other => panic!("a pooled request charged {other:?}"),
        }
        assert!(live.len() < 1000, "the blocks never filled");
    }
}

/// A reading of the free memory counts the empty device-local blocks the pool keeps (with a
/// live budget) as available, as an estimate of the room they give, and trims nothing: the pool
/// holds the same empty blocks after it. To see it fail, have `VulkanBackend::vram` report no
/// held bytes.
#[test]
#[ignore = "requires a Vulkan-capable GPU"]
fn a_reading_of_room_adds_the_kept_blocks_and_trims_nothing() {
    let be = VulkanBackend::new_with(Arc::new(retaining_config(1024))).expect("backend");
    let empty = keep_empty_blocks(&be);
    let reclaimable = be.shared.reclaimable();
    assert_eq!(
        reclaimable,
        if be.shared.has_mem_budget { empty } else { 0 },
        "the kept blocks count with a live budget only"
    );
    assert_eq!(be.vram().held, reclaimable, "VramInfo::held");
    // The driver's figure can move between two reads; the sum must hold at some pair.
    let mut last = (0, 0);
    let matched = (0..20).any(|_| {
        let raw = crate::vram_info(&be.shared, true);
        let counted = be.vram();
        last = (raw.available, counted.available);
        counted.available == raw.available.saturating_add(reclaimable).min(raw.total)
    });
    assert!(
        matched,
        "vram() is the guard's available ({}) plus the kept {reclaimable} B, up to the total; \
         got {}",
        last.0, last.1
    );
    let kept = be.shared.pool.empty_bytes();
    assert_eq!(
        be.shared.reclaimable(),
        reclaimable,
        "a reading released the kept blocks"
    );
    let _ = be.alloc_room();
    assert_eq!(
        be.shared.reclaimable(),
        reclaimable,
        "alloc_room trimmed the pool"
    );
    assert_eq!(
        be.shared.pool.empty_bytes(),
        kept,
        "a reading trimmed the pool"
    );
}

/// `INFR_KV_OVERFLOW`'s VRAM-first placement counts the empty blocks the pool keeps
/// (`memory.retain_mib`) as room: a KV buffer that fits only once they are destroyed has them
/// trimmed and stays in device memory, where without them it would go to system RAM. To see it
/// fail, have `VulkanBackend::kv_stays_in_vram` decide on its first reading alone, or take the
/// wait for the driver's reading out of `VulkanShared::release_reclaimable` (on RADV the KV
/// buffer is then refused by the guard's stale figure and goes to system RAM).
#[test]
#[ignore = "requires a Vulkan-capable GPU"]
fn a_kv_buffer_takes_vram_kept_by_empty_blocks() {
    let Some(be) = limited_with(4 * MAX_DEVICE_BLOCK, retaining_config(1024)) else {
        return;
    };
    if !be.spill_armed() {
        infr_testkit::note_skip(
            &"kv.overflow's placement is not armed on this device (unified memory)",
        );
        return;
    }
    // The placement's price of a KV buffer is probed once, with allocations of its own: done
    // before the room is measured.
    let _ = be.shared.kv_alloc_cost();
    let empty = keep_empty_blocks(&be);
    assert!(empty >= 16 * MIB, "kept {empty} B");
    // Room for less than two buffers (the placement keeps one more of its size free) until the
    // kept blocks are counted, and for two with them.
    const LEAVE: u64 = 16 * MIB;
    let bytes = (LEAVE + empty / 2) / 2;
    let committed = be.shared.kv_alloc_cost().0.committed(bytes);
    let lower = (2 * committed + 4 * MIB).saturating_sub(empty);
    let upper = 2 * committed;
    assert!(
        lower < upper,
        "a {bytes} B buffer (committing {committed} B) cannot sit between needing and fitting \
         the {empty} B kept"
    );
    let step = "room where the KV buffer needs the kept empty blocks to stay in VRAM";
    let Some((_filler, mut room)) = Room::place(&be, lower..upper, step) else {
        return;
    };
    assert_eq!(
        be.shared.pool.empty_bytes(),
        empty,
        "the filler preserved the kept empty blocks"
    );
    let before = be.kv_spill_counts();
    room.read();
    let kv = be
        .alloc(bytes as usize, BufferUsage::KvCache)
        .expect("the KV buffer");
    let after = be.kv_spill_counts();
    if !room.ensure(
        (
            after.vram_bufs - before.vram_bufs,
            after.host_bufs - before.host_bufs,
        ) == (1, 0),
        "the buffer stays in device memory",
    ) || !room.ensure(
        be.shared.pool.empty_bytes() == 0,
        "the kept blocks were trimmed",
    ) {
        return;
    }
    assert_pool_consistent(&be, "after the KV placement trimmed the kept blocks");
    drop(kv);
}

/// On unified memory, the spill to the other heap counts the empty blocks the pool keeps
/// (`memory.retain_mib`) as device-local room: a buffer that fits the device-local heap only
/// once they are destroyed has them trimmed and stays there, where without them it would be
/// spilled. To see it fail, have `make_buf_ex_once`'s spill check leave the kept blocks out.
#[test]
#[ignore = "requires a Vulkan-capable GPU"]
fn a_uma_buffer_takes_device_local_room_kept_by_empty_blocks() {
    let be = VulkanBackend::new_with(Arc::new(retaining_config(1024))).expect("backend");
    if be
        .shared
        .memory_plan
        .placement(crate::BufferClass::UmaSpill)
        .primary_type
        .is_none()
    {
        infr_testkit::note_skip(&"not a unified-memory device with an overflow heap");
        return;
    }
    if !be.shared.has_mem_budget {
        infr_testkit::note_skip(
            &"no VK_EXT_memory_budget, so empty blocks are not reclaimable room",
        );
        return;
    }
    let empty = keep_empty_blocks(&be);
    assert!(empty >= 32 * MIB, "kept {empty} B");
    // The margin `make_buf_ex_once` leaves the device-local heap, and the room the test
    // leaves above it once the filler is placed.
    const MARGIN: u64 = 256 * MIB;
    const LEAVE: u64 = 16 * MIB;
    let room = || {
        infr_testkit::settle::settled("the device-local room", || {
            crate::device_local_room(&be.shared)
        })
    };
    let filler = room()
        .checked_sub(MARGIN + LEAVE)
        .expect("device-local room above the spill margin");
    let filler = be
        .make_buf_ex(filler as usize, Location::GpuOnly, "filler", true, false)
        .expect("filler");
    assert!(
        !matches!(filler.backing, Backing::Vram { spilled: true, .. }),
        "the filler fitted the device-local heap"
    );
    let left = room();
    // Past the room left above the margin, within it once the kept blocks are counted.
    let size = left.saturating_sub(MARGIN) + empty / 2;
    assert!(
        size + MARGIN > left && size + MARGIN + 4 * MIB < left + empty,
        "a {size} B buffer needs the {empty} B kept with {left} B of device-local room"
    );
    let buf = be
        .make_buf_ex(size as usize, Location::GpuOnly, "test", true, false)
        .expect("the buffer");
    assert!(
        !matches!(buf.backing, Backing::Vram { spilled: true, .. }),
        "the buffer stays in the device-local heap"
    );
    assert_eq!(
        be.shared.pool.empty_bytes(),
        0,
        "the kept blocks were trimmed"
    );
    assert_pool_consistent(&be, "after the spill check trimmed the kept blocks");
    drop(buf);
    drop(filler);
}

/// On unified memory, once a filler brings device-local room below `UMA_SPILL_MARGIN` plus the
/// request's size while total UMA memory still has room, `make_buf_ex` spills a `Location::GpuOnly`
/// buffer to the `BufferClass::UmaSpill` overflow heap (`Backing::Vram { spilled: true, .. }`)
/// without charging `device_used`. To see it fail, have `uma_spill_target` return `None`.
#[test]
#[ignore = "requires a Vulkan-capable GPU"]
fn a_uma_buffer_spills_to_host_when_device_local_room_is_below_margin() {
    let be = VulkanBackend::new_with(Arc::new(retaining_config(0))).expect("backend");
    let Some(uma_spill_ty) = be
        .shared
        .memory_plan
        .placement(crate::BufferClass::UmaSpill)
        .primary_type
    else {
        infr_testkit::note_skip(&"not a unified-memory device with an overflow heap");
        return;
    };
    if !be.shared.has_mem_budget {
        infr_testkit::note_skip(
            &"no VK_EXT_memory_budget, so device-local room does not follow allocations",
        );
        return;
    }
    const MARGIN: u64 = 256 * MIB;
    const LEAVE: u64 = 16 * MIB;
    const BUF_SIZE: u64 = 64 * MIB;
    let room = || {
        infr_testkit::settle::settled("the device-local room", || {
            crate::device_local_room(&be.shared)
        })
    };
    let dl_room = room();
    let Some(filler_total) = dl_room.checked_sub(MARGIN + LEAVE).filter(|&f| f >= MIB) else {
        infr_testkit::note_skip(&format_args!(
            "device-local room ({dl_room} B) is too small for the filler and spill margin"
        ));
        return;
    };
    let total_room = guard_room(&be);
    if total_room < filler_total + BUF_SIZE + LEAVE {
        infr_testkit::note_skip(&format_args!(
            "total UMA room ({total_room} B) cannot hold the filler ({filler_total} B) \
             and spilled buffer ({BUF_SIZE} B)"
        ));
        return;
    }
    let max_chunk = be
        .shared
        .max_mem_alloc_size
        .min(u64::from(crate::max_storage_buffer_range()))
        .min(usize::MAX as u64)
        .max(MIB);
    let mut fillers = Vec::new();
    while let Some(need_fill) = room().checked_sub(MARGIN + LEAVE).filter(|&f| f >= MIB) {
        let chunk = need_fill.min(max_chunk);
        let filler = be
            .make_buf_ex(chunk as usize, Location::GpuOnly, "filler", true, false)
            .expect("filler");
        assert!(
            !matches!(filler.backing, Backing::Vram { spilled: true, .. }),
            "the filler fitted the device-local heap"
        );
        fillers.push(filler);
    }
    let left = room();
    assert!(
        left < MARGIN + BUF_SIZE,
        "remaining device-local room ({left} B) must be below margin + buffer ({} B)",
        MARGIN + BUF_SIZE
    );
    let used_before = device_used(&be);
    let buf = be
        .make_buf_ex(
            BUF_SIZE as usize,
            Location::GpuOnly,
            "uma-spill",
            true,
            false,
        )
        .expect("spilled UMA buffer");
    let used_after = device_used(&be);
    assert!(
        matches!(buf.backing, Backing::Vram { spilled: true, .. }),
        "expected UMA buffer to spill to host when device-local room ({left} B) < {} B",
        MARGIN + BUF_SIZE
    );
    let Backing::Vram { alloc, .. } = &buf.backing else {
        unreachable!("asserted Backing::Vram above");
    };
    assert_eq!(
        alloc.memory_type(),
        uma_spill_ty,
        "spilled UMA buffer must use the UmaSpill overflow memory type"
    );
    assert_eq!(
        used_after, used_before,
        "spilled UMA buffer must not increase device_used"
    );
    assert_pool_consistent(&be, "after the forced UMA spill");
    drop(buf);
    drop(fillers);
}

/// `Pool::trim` destroys every empty shared block and touches nothing live: the bytes it
/// returns are the empty blocks' of every type, the device-local ones `Pool::empty_bytes`
/// counted among them; the block count drops by the blocks destroyed and the opens count
/// does not move; and the `prof.vram` record of live allocations and the heap's own books are
/// what they were, so the buffers still live are freed exactly. To see it fail, have
/// `Pool::trim` clear the live record, or return 0.
#[test]
#[ignore = "requires a Vulkan-capable GPU"]
fn a_trim_frees_the_empty_blocks_and_keeps_the_pool_tally_exact() {
    let mut cfg = retaining_config(1024);
    cfg.prof.vram = true;
    let be = VulkanBackend::new_with(Arc::new(cfg)).expect("VulkanBackend");
    let pool = &be.shared.pool;
    // Keep one buffer live in each block, so some blocks survive the trim, and empty the
    // rest of them.
    let (mut live, _) = fill_blocks_unheld(&be);
    let mut kept = Vec::new();
    let mut seen = std::collections::HashSet::new();
    for buf in live.drain(..) {
        if let Backing::Pooled(alloc, _) = &buf.backing
            && seen.insert(vk::Handle::as_raw(pool.memory(alloc)))
        {
            kept.push(buf);
        }
    }
    drop(opening_buffer(&be));
    assert_pool_consistent(&be, "before the trim");

    let sorted = |b: Breakdown| {
        let mut live = b.live;
        live.sort_by_key(|&(ty, kind, bytes)| (ty, format!("{kind:?}"), bytes));
        (live, b.reserved)
    };
    let (live_before, reserved_before) = sorted(pool.breakdown().expect("prof.vram is on"));
    let (all_empty, empty_blocks, used_before) = pool.inspect(|heap| {
        (
            heap.types().map(|ty| heap.empty_bytes(ty)).sum::<u64>(),
            heap.types()
                .map(|ty| heap.type_stats(ty).empty_blocks)
                .sum::<usize>(),
            heap.stats().used_bytes,
        )
    });
    let device_local = pool.empty_bytes();
    assert!(
        device_local > 0 && empty_blocks > 0,
        "blocks were kept empty"
    );
    let (blocks, opens) = (pool.blocks(), pool.opens());

    let freed = pool.trim();
    assert_eq!(freed, all_empty, "trim returns the empty blocks' bytes");
    assert!(freed >= device_local);
    assert_eq!(pool.empty_bytes(), 0);
    assert_eq!(pool.blocks(), blocks - empty_blocks as u64);
    assert_eq!(pool.opens(), opens, "a trim opens nothing");
    let (live_after, reserved_after) = sorted(pool.breakdown().expect("prof.vram is on"));
    assert_eq!(live_after, live_before, "the live record is untouched");
    assert_eq!(reserved_after, reserved_before - freed);
    assert_eq!(pool.inspect(|heap| heap.stats().used_bytes), used_before);
    assert_pool_consistent(&be, "after the trim");

    // The buffers kept live are freed through the record the trim left: it holds exactly
    // their bytes fewer afterwards.
    let sub = |live: &[Live]| -> u64 {
        live.iter()
            .filter(|&&(_, kind, _)| kind == MemKind::Sub(Location::GpuOnly))
            .map(|&(_, _, bytes)| bytes)
            .sum()
    };
    let kept_bytes: u64 = kept
        .iter()
        .map(|buf| match &buf.backing {
            Backing::Pooled(alloc, _) => alloc.size(),
            _ => unreachable!("kept only pooled buffers"),
        })
        .sum();
    assert!(!kept.is_empty());
    drop(kept);
    let left = pool.breakdown().expect("prof.vram is on");
    assert_eq!(sub(&left.live), sub(&live_after) - kept_bytes);
    assert_pool_consistent(&be, "after the buffers kept live were freed");
}

/// Host-visible pooled blocks (`BufferUsage::Staging` / `CpuToGpu` and `BufferUsage::Readback` /
/// `GpuToCpu`): even with `memory.retain_mib` set, host-visible types do not keep multiple empty
/// blocks — emptying earlier blocks while another stays active destroys them immediately and keeps
/// the active block across `Pool::trim`, freeing the last block drops it to a single retained
/// empty block (reused on the next allocation), and `Pool::trim` / `release_reclaimable` destroys
/// that retained block while preserving live GPU work and exact `prof.vram` tallies.
#[test]
#[ignore = "requires a Vulkan-capable GPU"]
fn a_host_visible_block_follows_retention_and_trims_cleanly() {
    let mut cfg = retaining_config(1024);
    cfg.prof.vram = true;
    let be = VulkanBackend::new_with(Arc::new(cfg)).expect("VulkanBackend");
    let pool = &be.shared.pool;
    let size = (MIN_HOST_BLOCK / 4 * 3) as usize;
    let payload: Vec<u8> = (0..64 * 1024)
        .map(|i| ((i * 31 + 7) & 0xff) as u8)
        .collect();
    let sorted_live = |b: Breakdown| {
        let mut live = b.live;
        live.sort_by_key(|&(ty, kind, bytes)| (ty, format!("{kind:?}"), bytes));
        live
    };

    for usage in [BufferUsage::Staging, BufferUsage::Readback] {
        // Start each pass with zero pre-existing empty blocks.
        pool.trim();
        assert_pool_consistent(&be, "before host-visible pass");

        let first = be
            .make_alloc(size, usage)
            .expect("first host-visible pooled buffer");
        let ty = match &first.backing {
            Backing::Pooled(alloc, ptr) => {
                assert_eq!(alloc.kind(), AllocationKind::Shared);
                assert!(ptr.is_some(), "{usage:?}: host-visible buffer is mapped");
                assert!(
                    host_mappable(pool.memory_flags(alloc)),
                    "{usage:?}: memory type is host-visible and coherent"
                );
                alloc.memory_type()
            }
            _ => panic!("{usage:?}: expected a pooled buffer"),
        };
        let stats = || pool.inspect(|heap| heap.type_stats(ty));
        let start = stats();
        assert_eq!(
            (start.shared_blocks, start.empty_blocks),
            (1, 0),
            "{usage:?}: first allocation opens one active shared block"
        );

        // Grow through at least 3 shared blocks (4, 8, 16, 32 MiB on standard heaps).
        let mut live = vec![first];
        for i in 1..10 {
            let buf = be
                .make_alloc(size, usage)
                .expect("host-visible pooled buffer");
            let Backing::Pooled(alloc, _) = &buf.backing else {
                panic!("{usage:?}: expected a pooled buffer");
            };
            assert_eq!(alloc.kind(), AllocationKind::Shared);
            assert_eq!(alloc.memory_type(), ty);
            live.push(buf);
            assert_pool_consistent(&be, &format!("{usage:?}: after {} buffers", i + 1));
        }
        let grown = stats();
        assert!(
            grown.shared_blocks >= 3 && grown.empty_blocks == 0,
            "{usage:?}: host-visible type grew through multiple active blocks: {grown:?}"
        );

        // Keep one block active and drop all buffers from the other blocks. Because host-visible
        // types are excluded from `memory.retain_mib` retention, emptied earlier blocks are
        // destroyed immediately while the active block stays open.
        let active = live.pop().expect("active buffer in newest block");
        let (active_mem, active_block_bytes) = match &active.backing {
            Backing::Pooled(alloc, _) => (
                vk::Handle::as_raw(pool.memory(alloc)),
                pool.block_size(alloc),
            ),
            _ => unreachable!(),
        };
        let mut in_active_block = vec![active];
        for buf in live {
            let mem = match &buf.backing {
                Backing::Pooled(alloc, _) => vk::Handle::as_raw(pool.memory(alloc)),
                _ => unreachable!(),
            };
            if mem == active_mem {
                in_active_block.push(buf);
            } else {
                drop(buf);
            }
        }
        assert_pool_consistent(&be, &format!("{usage:?}: after dropping earlier blocks"));
        let retained_active = stats();
        assert_eq!(
            (
                retained_active.shared_blocks,
                retained_active.empty_blocks,
                retained_active.shared_bytes,
            ),
            (1, 0, active_block_bytes),
            "{usage:?}: earlier empty host-visible blocks were not kept by retain_mib; only \
             the active block remains"
        );

        // `Pool::trim` must leave the active host-visible block intact and preserve `prof.vram`
        // live tallies.
        let before_trim_blocks = pool.blocks();
        let live_before_trim = sorted_live(pool.breakdown().expect("prof.vram is on"));
        assert_eq!(
            pool.trim(),
            0,
            "{usage:?}: trim frees nothing while the host-visible block is active"
        );
        assert_eq!(pool.blocks(), before_trim_blocks);
        assert_eq!(
            sorted_live(pool.breakdown().expect("prof.vram is on")),
            live_before_trim
        );

        // Exercise live GPU execution with the active host-visible buffer before freeing it.
        let dev = be
            .make_alloc(payload.len(), BufferUsage::Activations)
            .expect("device-local activation buffer");
        let active_buf = &in_active_block[0];
        match usage {
            BufferUsage::Staging => {
                be.upload(active_buf, &payload).expect("upload to staging");
                be.copy_buffer(active_buf, &dev, payload.len())
                    .expect("GPU copy from host-visible staging to device");
                let mut check = vec![0u8; payload.len()];
                be.download(&dev, &mut check).expect("download from device");
                assert_eq!(check, payload, "GPU copy from active CpuToGpu block");
            }
            BufferUsage::Readback => {
                be.upload(&dev, &payload).expect("upload to device");
                be.copy_buffer(&dev, active_buf, payload.len())
                    .expect("GPU copy from device to host-visible readback");
                let mut check = vec![0u8; payload.len()];
                be.download(active_buf, &mut check)
                    .expect("read from active GpuToCpu block");
                assert_eq!(check, payload, "GPU copy to active GpuToCpu block");
            }
            _ => unreachable!(),
        }
        drop(dev);
        pool.trim();

        // Free all active buffers in the host-visible block: only that single last empty block
        // (`open_blocks == 1`) is retained.
        drop(in_active_block);
        assert_pool_consistent(&be, &format!("{usage:?}: after freeing all buffers"));
        let kept = stats();
        assert_eq!(
            (kept.shared_blocks, kept.empty_blocks, kept.shared_bytes),
            (1, 1, active_block_bytes),
            "{usage:?}: only the last empty host-visible block is retained"
        );
        let is_device_local = pool.inspect(|heap| {
            heap.backend().memory_properties().memory_types[ty as usize]
                .property_flags
                .contains(vk::MemoryPropertyFlags::DEVICE_LOCAL)
        });
        assert_eq!(
            pool.empty_bytes(),
            if is_device_local {
                active_block_bytes
            } else {
                0
            },
            "{usage:?}: Pool::empty_bytes reflects DEVICE_LOCAL flag on host-visible block"
        );

        // The retained empty block is reused without opening a new VkDeviceMemory.
        let opens_before_reuse = pool.opens();
        let reused = be
            .make_alloc(size, usage)
            .expect("reuse retained host-visible block");
        assert_eq!(
            pool.opens(),
            opens_before_reuse,
            "{usage:?}: retained host-visible block was reused"
        );
        assert_eq!(stats().empty_blocks, 0);
        drop(reused);
        assert_eq!(stats().empty_blocks, 1);

        // `Pool::trim` destroys the retained empty host-visible block and updates tallies cleanly.
        let blocks_before_trim = pool.blocks();
        let opens_before_trim = pool.opens();
        let reserved_before_trim = pool.breakdown().expect("prof.vram is on").reserved;
        let freed = pool.trim();
        assert_eq!(
            freed, active_block_bytes,
            "{usage:?}: trim destroys the retained empty host-visible block"
        );
        assert_eq!(pool.blocks(), blocks_before_trim - 1);
        assert_eq!(pool.opens(), opens_before_trim);
        assert_eq!(
            pool.breakdown().expect("prof.vram is on").reserved,
            reserved_before_trim - freed
        );
        assert_eq!(
            (
                stats().shared_blocks,
                stats().empty_blocks,
                stats().shared_bytes
            ),
            (0, 0, 0)
        );
        assert_pool_consistent(
            &be,
            &format!("{usage:?}: after trimming host-visible block"),
        );

        // Re-allocating after `trim` opens a fresh block, executes live GPU work, and
        // `release_reclaimable` also destroys the retained block when freed.
        let fresh = be
            .make_alloc(size, usage)
            .expect("re-allocate host-visible buffer after trim");
        let dev2 = be
            .make_alloc(payload.len(), BufferUsage::Activations)
            .expect("second device-local buffer");
        match usage {
            BufferUsage::Staging => {
                be.upload(&fresh, &payload).expect("upload after trim");
                be.copy_buffer(&fresh, &dev2, payload.len())
                    .expect("GPU copy after trim");
                let mut check = vec![0u8; payload.len()];
                be.download(&dev2, &mut check).expect("download after trim");
                assert_eq!(check, payload, "GPU execution after trim (CpuToGpu)");
            }
            BufferUsage::Readback => {
                be.upload(&dev2, &payload).expect("upload after trim");
                be.copy_buffer(&dev2, &fresh, payload.len())
                    .expect("GPU copy after trim");
                let mut check = vec![0u8; payload.len()];
                be.download(&fresh, &mut check).expect("read after trim");
                assert_eq!(check, payload, "GPU execution after trim (GpuToCpu)");
            }
            _ => unreachable!(),
        }
        drop(dev2);
        drop(fresh);
        assert_eq!(stats().empty_blocks, 1);
        let released = be.shared.release_reclaimable();
        assert!(
            released > 0,
            "{usage:?}: release_reclaimable frees retained host block"
        );
        assert_eq!(
            (
                stats().shared_blocks,
                stats().empty_blocks,
                stats().shared_bytes
            ),
            (0, 0, 0),
            "{usage:?}: release_reclaimable destroyed the retained host-visible block"
        );
        assert_pool_consistent(&be, &format!("{usage:?}: after release_reclaimable"));
    }
}
