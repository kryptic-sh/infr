//! What a device-local allocation commits, for the VRAM guard (`VulkanBackend::check_vram_commit`),
//! and the pool that makes it.
//!
//! A buffer below `DEDICATED_MIN`, and an activation buffer below `memory.act_pool_max_mib`
//! ([`dedicates`]), is sub-allocated from a shared block of its memory type, and a device's live
//! memory budget counts each such block whole from the moment it is opened (on a
//! driver whose own figure does not, the backend holds the reading at the budget it had at open,
//! which makes it so: `VulkanShared::budget_ceiling`). A pooled buffer that lands in the free
//! space of an open block therefore commits nothing new, and one that opens a block commits the
//! whole block, whatever its own size. [`heapr::Heap::alloc`] says which of the two a request will
//! do before it does it: it hands the closure it is given the plan it is about to commit, and
//! `Pool::allocate` turns that plan into a [`Commit`] for the guard, so the guard's check of what
//! an allocation commits and the allocation itself cannot be split by another thread's.
//!
//! The pool is a [`heapr::Heap`] over a [`heapr_vulkan::VkBackend`] and a [`BlockPolicy`] (infr's
//! own, around [`heapr_vulkan::VkPolicy`]) behind one lock, and is the only way to reach them:
//!
//! - The memory type is [`heapr_vulkan::memory_type_for`]: the first type the buffer accepts with
//!   the flags its location prefers, else the first with the flags it requires (device-local for
//!   `GpuOnly`; host-visible, coherent and device-local, else host-visible and coherent, for
//!   `CpuToGpu`; host-visible, coherent and cached, else host-visible and coherent, for
//!   `GpuToCpu`). A `CpuToGpu` request that fails in its preferred type is retried in the first
//!   host-visible, coherent type, as gpu-allocator 0.28 did.
//! - The shared block a memory type opens is the type's minimum block size doubled once per shared
//!   block it already has open (at most seven times), capped at its maximum
//!   ([`BlockSizing`]: `memory.block_min_mib` and `memory.block_max_mib` for a type that is not
//!   host-visible, by default [`MIN_DEVICE_BLOCK`] and [`MAX_DEVICE_BLOCK`]; [`MIN_HOST_BLOCK`] and
//!   [`MAX_HOST_BLOCK`] for a host-visible one, by its flags). A request larger than the block its
//!   type would open next gets a personal block of its own, with no dedicated info chained, and is
//!   charged its size, except that a shared request in `[DEDICATED_MIN, memory.act_pool_max_mib)`
//!   (an activation `memory.act_pool_max_mib` pools) opens a shared block at least its own size
//!   instead, and is charged that block. A dedicated request ([`DedicatedBuffer`]) gets one with
//!   `VkMemoryDedicatedAllocateInfo`. When the guard refuses a block bigger than the request that
//!   opens it, the allocation is planned again once with a block the request's size
//!   ([`BlockPolicy`]'s `fit_request`).
//! - An emptied shared block is destroyed unless it is the last one open in its type, or its type
//!   is device-local and not host-visible and its empty blocks, this one included, fit
//!   `memory.retain_mib` (the policy's `retain_empty`). At the default of 0 the block kept is the
//!   last one to empty, whatever its size. [`Pool::trim`] destroys every empty block, the kept ones
//!   included.
//! - Every block carries `VK_MEMORY_ALLOCATE_DEVICE_ADDRESS_BIT` and every host-visible one is
//!   mapped whole, which the host fill and copy paths rely on.
//!
//! Two departures from gpu-allocator, both documented by `heapr_vulkan` and both reachable only
//! on a device with a heap small enough to matter: a `CpuToGpu` request that does not fit its
//! first type's heap falls back to host memory as it did, but a fallback that does not fit its
//! heap either is refused ([`heapr_vulkan::VkErr::HeapTooSmall`]) without asking the driver, where
//! gpu-allocator asked it; and a type's block size is capped at its heap's size, so a small heap
//! (a 3 MiB BAR heap, say; host blocks stop at 64 MiB, so a 256 MiB window is never capped) opens
//! the largest block it can hold, where gpu-allocator opened one the driver refused and sent the
//! request to host memory (a `CpuToGpu` one) or failed it (any other).
//!
//! The backend's own placements (`VulkanBackend::alloc_vram_mapped`: the unified-memory spill, the
//! `kv.overflow` host KV buffers and the system-placed upload staging ring) are made in the same
//! heap, in the exact memory type the backend chose ([`Pool::allocate_in_type`]), so the heap's
//! blocks are every `VkDeviceMemory` the backend holds but the P2P ones and the UMA probe's
//! host-pointer import.
//!
//! With `prof.vram` on, [`Pool`] also keeps every live allocation's memory type and kind, for the
//! checkpoints' breakdown by memory type ([`Pool::breakdown`]). It always counts the blocks it
//! opens ([`Pool::opens`]).

use std::cell::Cell;
use std::collections::HashMap;
use std::mem::ManuallyDrop;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Arc, Mutex};

use ash::vk;
use heapr::{Allocation, AllocationKind, Heap, HeapErr, Policy};
use heapr_vulkan::{
    allocate, AllocationSizes, DedicatedBuffer, Location, MemoryTypeSel, VkBackend, VkErr, VkPolicy,
};
use infr_core::error::{backend as be, Error, Result};

use crate::{DEDICATED_MIN, VRAM_GUARD_MIN_ALLOC};

/// The first shared block of a memory type that is not host-visible. The budget counts an open
/// block whole and the policy keeps a type's last block for the whole session, so a small heap
/// (2 GiB on a laptop GPU) must not lose a fixed 256 MiB to the few MiB of small buffers a model
/// keeps in it. It is the smallest block gpu-allocator would open.
pub(crate) const MIN_DEVICE_BLOCK: u64 = 4 << 20;

/// The most a shared block of a device-local memory type grows to: the fixed size gpu-allocator
/// used before block sizes were requestable, so a type that fills keeps the large blocks that
/// waste the fewest `VkDeviceMemory` objects.
pub(crate) const MAX_DEVICE_BLOCK: u64 = 256 << 20;

/// The first shared block of a host-visible memory type, for the same reason as
/// [`MIN_DEVICE_BLOCK`].
pub(crate) const MIN_HOST_BLOCK: u64 = 4 << 20;

/// The most a shared block of a host-visible memory type grows to: gpu-allocator's former fixed
/// size for one.
pub(crate) const MAX_HOST_BLOCK: u64 = 64 << 20;

/// The block sizes the pool opens at the default `memory.block_min_mib` and
/// `memory.block_max_mib`, which `heapr_vulkan`'s own default also is.
pub(crate) fn allocation_sizes() -> AllocationSizes {
    AllocationSizes {
        device_min: MIN_DEVICE_BLOCK,
        device_max: MAX_DEVICE_BLOCK,
        host_min: MIN_HOST_BLOCK,
        host_max: MAX_HOST_BLOCK,
    }
}

/// `heapr_vulkan`'s own policy for a device with memory `props` and `max_allocation_size`
/// (`maxMemoryAllocationSize`): [`allocation_sizes`], capped at `max_allocation_size` and at each
/// type's heap, keeping a type's last block. The rule [`BlockPolicy`] follows at its defaults,
/// which its tests hold it to.
#[cfg(test)]
pub(crate) fn block_policy(
    props: &vk::PhysicalDeviceMemoryProperties,
    max_allocation_size: u64,
) -> VkPolicy {
    VkPolicy::new(props, max_allocation_size).with_sizes(allocation_sizes())
}

/// The pool's block tunables, resolved for one device: the schedule of a memory type that is not
/// host-visible (`memory.block_min_mib`, `memory.block_max_mib`), the emptied blocks a
/// device-local type that is not host-visible keeps (`memory.retain_mib`), and the size below
/// which an activation is pooled (`memory.act_pool_max_mib`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct BlockSizing {
    /// The first shared block of a type that is not host-visible, in bytes.
    pub(crate) device_min: u64,
    /// The largest shared block of such a type, in bytes.
    pub(crate) device_max: u64,
    /// The most bytes of empty shared blocks a device-local type that is not host-visible keeps
    /// while it has more than one shared block open: the cap is on the type's empty bytes, its
    /// last block's included. A type with one block open keeps it whatever this is; at 0 a type
    /// keeps only that last block.
    pub(crate) retain_bytes: u64,
    /// The size, in bytes, below which an activation buffer is pooled (`memory.act_pool_max_mib`).
    /// Shared requests in `[DEDICATED_MIN, act_pool_max_bytes)` open a shared block at least their
    /// own size; at the default (`DEDICATED_MIN`), that range is empty and [`BlockPolicy`] matches
    /// [`VkPolicy`].
    pub(crate) act_pool_max_bytes: u64,
}

impl BlockSizing {
    /// The values `tuning` resolved, on a device that reports a live memory budget or not
    /// (`live_budget`). Without one the guard charges each allocation its own size from
    /// `device_used`, which a kept empty block is not in, so `retain_bytes` is 0 (each type keeps
    /// only its last block) whatever `memory.retain_mib` says.
    pub(crate) fn from_tuning(tuning: &crate::tuning::Tuning, live_budget: bool) -> Self {
        let mib = |v: u32| u64::from(v) << 20;
        BlockSizing {
            device_min: mib(tuning.block_min_mib),
            device_max: mib(tuning.block_max_mib),
            retain_bytes: if live_budget {
                mib(tuning.retain_mib)
            } else {
                0
            },
            act_pool_max_bytes: mib(tuning.act_pool_max_mib),
        }
    }

    /// The block schedule: these device sizes, and the host-visible pair as it always is.
    fn sizes(self) -> AllocationSizes {
        AllocationSizes {
            device_min: self.device_min,
            device_max: self.device_max,
            ..allocation_sizes()
        }
    }
}

#[cfg(test)]
impl Default for BlockSizing {
    /// The tunables' generic defaults: [`allocation_sizes`], a retention budget of 0 (so each
    /// type keeps only its last block), and `act_pool_max_bytes` at [`DEDICATED_MIN`].
    fn default() -> Self {
        let sizes = allocation_sizes();
        BlockSizing {
            device_min: sizes.device_min,
            device_max: sizes.device_max,
            retain_bytes: 0,
            act_pool_max_bytes: DEDICATED_MIN,
        }
    }
}

/// The pool's block policy: [`VkPolicy`]'s block schedule at the sizes [`BlockSizing`] gives, and
/// its keep-the-last-block rule widened by a retention budget for the types the tuned schedule
/// applies to that are device-local: device-local and not host-visible, so a ReBAR window or a
/// unified-memory host-visible type keeps only its last block.
#[derive(Debug, Clone)]
pub(crate) struct BlockPolicy {
    inner: VkPolicy,
    /// Bit `t` is set when memory type `t` may keep emptied blocks: device-local and not
    /// host-visible (a device has at most 32 types).
    retaining: u32,
    /// [`BlockSizing::retain_bytes`].
    retain_bytes: u64,
    /// [`BlockSizing::act_pool_max_bytes`].
    act_pool_max_bytes: u64,
    /// While set, `block_size` answers the request itself, so the heap opens a shared block that
    /// holds exactly that request: what [`allocate_fitted`] asks for once, after the guard refused
    /// a block bigger than the request. It is an `Arc` of an atomic so that the [`Fitting`] that
    /// clears it can outlive the borrow of the heap the allocation needs, and so that a panic
    /// inside the allocation still clears it. A clone of the policy shares it.
    ///
    /// A right-sized block is a shared block like any other: it counts in `open_blocks`, which
    /// advances [`VkPolicy`]'s doubling schedule, so the block the type opens next is bigger for
    /// it, as it is for a block the schedule sized.
    fit_request: Arc<AtomicBool>,
}

impl BlockPolicy {
    /// The policy of a device with memory `props` and `max_allocation_size`
    /// (`maxMemoryAllocationSize`), at `sizing`: the schedule is capped at `max_allocation_size`
    /// and at each type's heap, as [`VkPolicy`] caps it.
    pub(crate) fn new(
        props: &vk::PhysicalDeviceMemoryProperties,
        max_allocation_size: u64,
        sizing: BlockSizing,
    ) -> Self {
        BlockPolicy {
            inner: VkPolicy::new(props, max_allocation_size).with_sizes(sizing.sizes()),
            retaining: retaining_mask(props),
            retain_bytes: sizing.retain_bytes,
            act_pool_max_bytes: sizing.act_pool_max_bytes,
            fit_request: Arc::new(AtomicBool::new(false)),
        }
    }

    fn retains(&self, memory_type: u32) -> bool {
        1u32.checked_shl(memory_type)
            .is_some_and(|bit| self.retaining & bit != 0)
    }
}

impl Policy for BlockPolicy {
    /// [`VkPolicy`]'s schedule, under which a request bigger than the block is personal, except
    /// that a request in `[DEDICATED_MIN, act_pool_max_bytes)` opens a shared block at least its
    /// own size: such a request reaches the heap shared only as an activation
    /// `memory.act_pool_max_mib` pooled ([`dedicates`]), and a personal block is destroyed when
    /// its allocation is freed, as the dedicated block pooling it replaces was. At the default
    /// (`act_pool_max_bytes == DEDICATED_MIN`), that range is empty and this matches [`VkPolicy`].
    fn block_size(&self, memory_type: u32, open_blocks: usize, request: u64) -> u64 {
        if self.fit_request.load(Ordering::Relaxed) {
            // heapr opens a shared block of this size, not a personal one, for a request that is
            // not bigger than the answer; a fresh block starts at offset 0, so the alignment needs
            // no room.
            return request;
        }
        let block = self.inner.block_size(memory_type, open_blocks, request);
        if request >= DEDICATED_MIN && request < self.act_pool_max_bytes {
            block.max(request)
        } else {
            block
        }
    }

    /// A type's last block is kept, as [`VkPolicy`] keeps it; so is any emptied block of a
    /// device-local type that is not host-visible while that type's empty blocks, this one
    /// included (heapr's `empty_bytes`), fit the retention budget.
    fn retain_empty(
        &self,
        memory_type: u32,
        _block_size: u64,
        open_blocks: usize,
        empty_bytes: u64,
    ) -> bool {
        open_blocks == 1
            || (self.retain_bytes > 0
                && self.retains(memory_type)
                && empty_bytes <= self.retain_bytes)
    }
}

/// The memory types of `props` that may keep emptied blocks ([`BlockPolicy`]): device-local and
/// not host-visible, as a bit per type index.
fn retaining_mask(props: &vk::PhysicalDeviceMemoryProperties) -> u32 {
    let count = (props.memory_type_count as usize).min(props.memory_types.len());
    props.memory_types[..count]
        .iter()
        .enumerate()
        .filter(|(_, t)| {
            t.property_flags
                .contains(vk::MemoryPropertyFlags::DEVICE_LOCAL)
                && !t
                    .property_flags
                    .contains(vk::MemoryPropertyFlags::HOST_VISIBLE)
        })
        .fold(0, |mask, (i, _)| mask | 1 << i)
}

/// The bytes held by empty shared blocks of the memory types `counted` accepts: what
/// [`Heap::trim`] would free there now.
fn empty_bytes_of<A: heapr::HeapBackend, P: Policy>(
    heap: &Heap<A, P>,
    counted: impl Fn(u32) -> bool,
) -> u64 {
    heap.types()
        .filter(|&ty| counted(ty))
        .map(|ty| heap.empty_bytes(ty))
        .sum()
}

/// `attempts` (the `Heap::alloc` calls of an allocation: a fallback to another memory type, or the
/// re-plan after a refusal, each telling the callback the plan it is about to commit) and whether
/// what it returned opened a block: a successful allocation's plan is the last one any attempt
/// reported, since an attempt that fails after its plan is followed by the retry or by the error.
/// A shared block, a personal one and a dedicated one each open a `VkDeviceMemory`; a range of an
/// open block does not.
fn opening<T, E>(
    attempts: impl FnOnce(&mut dyn FnMut(&heapr::Commit)) -> std::result::Result<T, E>,
) -> (std::result::Result<T, E>, bool) {
    let mut last = None;
    let out = attempts(&mut |plan| last = Some(*plan));
    let opened = out.is_ok() && last.is_some_and(|plan| plan != heapr::Commit::InOpenBlock);
    (out, opened)
}

/// What admitting a device-local allocation commits on a device whose live budget counts
/// the pool's blocks whole.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Commit {
    /// An allocation of its own (dedicated, a block of its own, or the unified-memory spill), or
    /// any allocation on a device without a live budget: the bytes it asks for.
    Own(u64),
    /// A sub-allocation inside a shared block already open: nothing new.
    InOpenBlock,
    /// A sub-allocation no open block has room for: the whole block it opens.
    NewBlock { block: u64, request: u64 },
}

impl Commit {
    /// The bytes this takes from the budget.
    pub(crate) fn bytes(self) -> u64 {
        match self {
            Commit::Own(bytes) => bytes,
            Commit::InOpenBlock => 0,
            Commit::NewBlock { block, .. } => block,
        }
    }

    /// The bytes the guard checks against the budget, or `None` when it lets this through
    /// unasked: below [`VRAM_GUARD_MIN_ALLOC`], so a sub-allocation inside an open block never
    /// costs a driver query, while one that opens a block is checked whatever its own size, except
    /// the block of exactly the request's size that follows a refused schedule block
    /// ([`allocate_fitted`]), which is let through when it is below the minimum
    /// (B-POOL-FIT-REQUEST-UNTRACKED).
    pub(crate) fn checked(self) -> Option<u64> {
        let bytes = self.bytes();
        (bytes >= VRAM_GUARD_MIN_ALLOC).then_some(bytes)
    }
}

/// The guard's decision: whether an allocation committing `commit` is admitted, `reading` giving
/// the budget's (used, budget) bytes. A commitment the guard lets through unasked
/// ([`Commit::checked`]) is admitted without a reading, so it costs no driver query.
pub(crate) fn admits(commit: Commit, reading: impl FnOnce() -> (u64, u64)) -> bool {
    match commit.checked() {
        None => true,
        Some(want) => {
            let (used, budget) = reading();
            fits_budget(used, want, budget)
        }
    }
}

/// Whether `want` more bytes fit a budget of which `used` is already taken: the comparison the
/// guard and the VRAM-first KV placement share.
pub(crate) fn fits_budget(used: u64, want: u64, budget: u64) -> bool {
    used.saturating_add(want) <= budget
}

/// What the guard is asked about a request that [`heapr::Heap::alloc`] plans to commit as `plan`:
/// `size` is the request's size, and `live` a device with a live budget, without one of which the
/// guard counts this backend's own allocations by their size, so every request is charged that.
/// With one, the plan decides, whatever the request's size: a dedicated or personal block is
/// charged its size, and a shared request (an activation `memory.act_pool_max_mib` pools at
/// [`DEDICATED_MIN`] or more included) what it opens.
fn charged(plan: &heapr::Commit, size: u64, live: bool) -> Commit {
    if !live {
        return Commit::Own(size);
    }
    match *plan {
        heapr::Commit::Own(bytes) | heapr::Commit::Personal(bytes) => Commit::Own(bytes),
        heapr::Commit::InOpenBlock => Commit::InOpenBlock,
        heapr::Commit::NewBlock {
            block_size,
            request,
        } => Commit::NewBlock {
            block: block_size,
            request,
        },
    }
}

/// What a buffer the backend allocates from the pool is for, which decides the size from which it
/// gets a dedicated `VkDeviceMemory` ([`dedicates`]).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum PoolUse {
    /// Dedicated whatever its size: a KV cache buffer, a weight or paged-MoE arena block, and
    /// whatever else asks for it (`make_buf_ex`'s `force_dedicated`).
    Dedicated,
    /// A forward's activation buffer: dedicated from `memory.act_pool_max_mib`.
    Activations,
    /// Any other buffer: dedicated from [`DEDICATED_MIN`].
    Other,
}

/// Whether a buffer for `pool_use` whose memory requirements are `size` bytes gets a dedicated
/// block, at `tuning`'s `memory.act_pool_max_mib`. The pool's policy opens a shared block at least
/// the size of a pooled request of [`DEDICATED_MIN`] or more ([`BlockPolicy`]), and the guard
/// charges it as any shared request ([`charged`]).
pub(crate) fn dedicates(pool_use: PoolUse, size: u64, tuning: &crate::tuning::Tuning) -> bool {
    match pool_use {
        PoolUse::Dedicated => true,
        PoolUse::Activations => size >= u64::from(tuning.act_pool_max_mib) << 20,
        PoolUse::Other => size >= DEDICATED_MIN,
    }
}

/// Sets [`BlockPolicy::fit_request`] for as long as it lives, and clears it when dropped, whichever
/// way the allocation under it ends.
struct Fitting(Arc<AtomicBool>);

impl Fitting {
    fn set(flag: &Arc<AtomicBool>) -> Self {
        flag.store(true, Ordering::Relaxed);
        Fitting(Arc::clone(flag))
    }
}

impl Drop for Fitting {
    fn drop(&mut self) {
        self.0.store(false, Ordering::Relaxed);
    }
}

/// `place` (which commits one request to `heap`, handing the closure it is given the plan it is
/// about to commit), with the guard asked about each plan as `charged` makes of it (`size` and
/// `live` as there), and `saw` told each plan first.
///
/// When the guard refuses a block the request opens that is bigger than the request, the whole
/// allocation is planned again, once and under the same lock, with the block sized to the request
/// ([`BlockPolicy::fit_request`]): near the budget a block the room cannot hold is no reason to
/// refuse a request it can. Any other refusal, or the backend's error, is returned as it came, and
/// the answer to the second attempt is the answer. It reads no budget itself: the guard's
/// refusal is the signal, so nothing is asked of the driver that the guard did not ask.
fn allocate_fitted<A: heapr::HeapBackend, T, E>(
    heap: &mut Heap<A, BlockPolicy>,
    size: u64,
    live: bool,
    saw: &mut dyn FnMut(&heapr::Commit),
    mut admit: impl FnMut(Commit) -> std::result::Result<(), E>,
    mut place: impl FnMut(
        &mut Heap<A, BlockPolicy>,
        &mut dyn FnMut(&heapr::Commit) -> std::result::Result<(), E>,
    ) -> std::result::Result<T, HeapErr<A::Err, E>>,
) -> std::result::Result<T, HeapErr<A::Err, E>> {
    let fit = Arc::clone(&heap.policy().fit_request);
    let block_refused = Cell::new(false);
    let mut attempt = |heap: &mut Heap<A, BlockPolicy>| {
        place(heap, &mut |plan| {
            saw(plan);
            let commit = charged(plan, size, live);
            let verdict = admit(commit);
            if verdict.is_err() {
                block_refused
                    .set(matches!(commit, Commit::NewBlock { block, request } if block > request));
            }
            verdict
        })
    };
    let first = attempt(heap);
    if !(matches!(first, Err(HeapErr::Refused(_))) && block_refused.get()) {
        return first;
    }
    let _fitting = Fitting::set(&fit);
    attempt(heap)
}

/// A failed allocation attempt, and whether giving the held activation buffers back and trying
/// again ([`try_after_release`]) can change the answer.
#[derive(Debug)]
pub(crate) struct Failed {
    pub(crate) error: Error,
    retry: bool,
}

impl From<Error> for Failed {
    /// An error that freeing memory may cure: the guard's refusal, the driver's out of memory.
    fn from(error: Error) -> Self {
        Failed { error, retry: true }
    }
}

impl From<HeapErr<VkErr, Error>> for Failed {
    fn from(e: HeapErr<VkErr, Error>) -> Self {
        match e {
            HeapErr::Refused(error) => error.into(),
            // The request is bigger than the heap its memory type is in: freeing memory cannot
            // make the heap bigger, so nothing a retry does differs from the first attempt.
            HeapErr::Backend(VkErr::HeapTooSmall) => Failed {
                error: be(format!("heapr_vulkan::allocate: {}", VkErr::HeapTooSmall)),
                retry: false,
            },
            other => be(format!("heapr_vulkan::allocate: {other}")).into(),
        }
    }
}

/// `once`, and once more if it failed in a way a retry can cure and `release` gave memory back
/// (`release` returns the bytes it freed).
pub(crate) fn try_after_release<T>(
    mut once: impl FnMut() -> std::result::Result<T, Failed>,
    release: impl FnOnce() -> u64,
) -> Result<T> {
    match once() {
        Err(Failed { retry: true, .. }) if release() > 0 => once().map_err(|f| f.error),
        made => made.map_err(|f| f.error),
    }
}

/// What a live allocation is, for the `prof.vram` breakdown by memory type
/// ([`Pool::breakdown`]).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum MemKind {
    /// A sub-allocation in one of a memory type's shared blocks, at the location it asked for.
    Sub(Location),
    /// An allocation with a block of its own: a dedicated one, or one larger than its memory
    /// type's shared block (a personal block).
    Own(Location),
    /// A mapped block of its own in a memory type the backend chose itself (`alloc_vram_mapped`,
    /// [`Pool::allocate_in_type`]), charged to `device_used`.
    Mapped,
    /// The same, not charged to `device_used`: the unified-memory spill or a `kv.overflow` host KV
    /// buffer.
    MappedSpill,
    /// The same, not charged to `device_used`: a host-memory upload staging slot the backend
    /// placed itself (`memory.staging_ring` = `system` on a discrete device).
    MappedStaging,
}

impl MemKind {
    /// Whether an allocation of this kind has a `VkDeviceMemory` of its own, which the heap counts
    /// whole among its blocks: every kind but a range of a shared block.
    pub(crate) fn own_block(self) -> bool {
        !matches!(self, MemKind::Sub(_))
    }
}

/// Bytes in one memory type, of one kind: a single live allocation in [`Pool`]'s record of them,
/// or the sum of every allocation of that type and kind in a [`Breakdown`].
pub(crate) type Live = (usize, MemKind, u64);

/// The live memory a `prof.vram` checkpoint breaks down, read at one instant.
pub(crate) struct Breakdown {
    /// Live bytes by memory type and kind, each pair once.
    pub(crate) live: Vec<Live>,
    /// Each memory type's open shared blocks' bytes, by type index.
    pub(crate) blocks: Vec<u64>,
    /// The bytes of every block the heap holds, shared, personal and dedicated.
    pub(crate) reserved: u64,
}

/// The heap behind [`Pool`]'s lock, with the record `prof.vram` keeps.
struct PoolInner {
    /// Taken out and destroyed by [`Pool`]'s `Drop`, which is the only place it is missing.
    heap: ManuallyDrop<Heap<VkBackend, BlockPolicy>>,
    /// With [`Pool::track`] on, every live allocation by its `(VkDeviceMemory, offset)`: its
    /// memory type, kind and bytes, for [`Pool::breakdown`]. Empty with it off.
    live: HashMap<(u64, u64), Live>,
}

/// A [`heapr::Heap`] of Vulkan memory behind one lock: the only way to allocate from it or free to
/// it. Must be dropped before the device it allocates from is destroyed, once the GPU is done with
/// every block (a hung device leaks it instead: `VulkanShared`'s `Drop`).
pub(crate) struct Pool {
    inner: Mutex<PoolInner>,
    /// Each memory type's property flags, by index: what [`Pool::memory_flags`] answers without
    /// the lock.
    types: Vec<vk::MemoryPropertyFlags>,
    /// Blocks made since the pool was: shared, personal and dedicated, counted when the
    /// allocation that opened one succeeds. Written under the lock.
    opens: AtomicU64,
    /// `prof.vram`: keep [`PoolInner::live`]. Read outside the lock, so with it off allocating
    /// and freeing pay for this check alone.
    track: bool,
}

impl Pool {
    /// A pool of `device`'s memory, of which `props` are the physical device's properties.
    /// `max_allocation_size` is `maxMemoryAllocationSize` and `sizing` the block tunables
    /// ([`BlockPolicy::new`]). `track` keeps the live allocations [`Pool::breakdown`] reads
    /// (`prof.vram`).
    ///
    /// Every block carries the device-address flag, as the paged-MoE and resident-weight arena
    /// buffers (created with `SHADER_DEVICE_ADDRESS` usage) need it before they can be bound.
    ///
    /// # Safety
    ///
    /// What [`VkBackend::new`] asks, with `bufferDeviceAddress` enabled on `device`:
    ///
    /// - `device` is valid, and outlives the pool: the pool is dropped before it is destroyed;
    /// - `device` is Vulkan 1.1 or later;
    /// - `props` are `device`'s physical device's;
    /// - the GPU is done with a block's memory before it is freed ([`Pool::free`]) or the pool is
    ///   dropped;
    /// - nothing else frees or unmaps the blocks.
    pub(crate) unsafe fn new(
        device: ash::Device,
        props: vk::PhysicalDeviceMemoryProperties,
        max_allocation_size: u64,
        sizing: BlockSizing,
        track: bool,
    ) -> Self {
        let types: Vec<vk::MemoryPropertyFlags> = props.memory_types
            [..props.memory_type_count as usize]
            .iter()
            .map(|t| t.property_flags)
            .collect();
        // SAFETY: the caller's contract is `VkBackend::new`'s, with the device-address feature
        // enabled (`VulkanShared::new` requires it of the device).
        let backend = unsafe { VkBackend::new(device, props, true) };
        Pool {
            inner: Mutex::new(PoolInner {
                heap: ManuallyDrop::new(Heap::new(
                    backend,
                    BlockPolicy::new(&props, max_allocation_size, sizing),
                )),
                live: HashMap::new(),
            }),
            types,
            opens: AtomicU64::new(0),
            track,
        }
    }

    fn lock(&self) -> std::sync::MutexGuard<'_, PoolInner> {
        self.inner
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
    }

    /// Allocate `requirements` at `location`: a block of its own for `dedicated`, else a range of
    /// a shared block (or a personal block, when it is larger than the next shared one), after
    /// `admit` has accepted what it commits ([`charged`]; `live` as there). `admit` runs under the
    /// pool's lock, so no other allocation can take the free range it was told about before this
    /// one lands in it. It is asked again for each further plan the allocation makes: a `CpuToGpu`
    /// request that falls back to host memory, and a request whose block the guard refused, which
    /// is planned again with a block sized to the request ([`allocate_fitted`]).
    pub(crate) fn allocate(
        &self,
        requirements: vk::MemoryRequirements,
        location: Location,
        dedicated: Option<DedicatedBuffer>,
        live: bool,
        mut admit: impl FnMut(Commit) -> Result<()>,
    ) -> std::result::Result<Allocation, Failed> {
        let size = requirements.size;
        let mut inner = self.lock();
        let (placed, opened) = opening(|saw| {
            allocate_fitted(
                &mut inner.heap,
                size,
                live,
                saw,
                &mut admit,
                |heap, admit| allocate(heap, location, requirements, dedicated, admit),
            )
        });
        let allocation = placed?.allocation;
        self.count_open(opened);
        let kind = match allocation.kind() {
            AllocationKind::Shared => MemKind::Sub(location),
            AllocationKind::Personal | AllocationKind::Dedicated => MemKind::Own(location),
        };
        self.record(&mut inner, &allocation, kind);
        Ok(allocation)
    }

    /// Allocate `requirements` as a dedicated block for `dedicated` in exactly memory type `ty`
    /// ([`MemoryTypeSel::Explicit`]: no other type is tried), recorded for the breakdown as `kind`.
    /// Nothing is asked of the guard here: what such an allocation may take is the caller's
    /// decision, made before it calls (`alloc_vram_mapped`). A block of a host-visible type is
    /// mapped for its life ([`Pool::mapped_ptr`]).
    pub(crate) fn allocate_in_type(
        &self,
        requirements: vk::MemoryRequirements,
        ty: u32,
        dedicated: DedicatedBuffer,
        kind: MemKind,
    ) -> Result<Allocation> {
        let mut inner = self.lock();
        let (placed, opened) = opening(|saw| {
            allocate(
                &mut inner.heap,
                MemoryTypeSel::Explicit(ty),
                requirements,
                Some(dedicated),
                |plan| {
                    saw(plan);
                    Ok::<(), std::convert::Infallible>(())
                },
            )
        });
        let placed =
            placed.map_err(|e| be(format!("heapr_vulkan::allocate in memory type {ty}: {e}")))?;
        self.count_open(opened);
        self.record(&mut inner, &placed.allocation, kind);
        Ok(placed.allocation)
    }

    /// Count a block an allocation opened ([`Pool::opens`]); called under the lock.
    fn count_open(&self, opened: bool) {
        if opened {
            self.opens.fetch_add(1, Ordering::Relaxed);
        }
    }

    /// Keep `allocation`, of `kind`, in the breakdown's record ([`PoolInner::live`]), with the
    /// breakdown on; balanced in [`Pool::free`].
    fn record(&self, inner: &mut PoolInner, allocation: &Allocation, kind: MemKind) {
        if self.track {
            let PoolInner { heap, live } = inner;
            let memory = vk::Handle::as_raw(heap.block(allocation).memory());
            live.insert(
                (memory, allocation.offset()),
                (allocation.memory_type() as usize, kind, allocation.size()),
            );
        }
    }

    /// Return `alloc` to the heap, which destroys its block when it was a block of its own, or
    /// emptied a shared block that is not its type's last.
    pub(crate) fn free(&self, alloc: Allocation) {
        let mut inner = self.lock();
        if self.track {
            let memory = vk::Handle::as_raw(inner.heap.block(&alloc).memory());
            inner.live.remove(&(memory, alloc.offset()));
        }
        inner.heap.free(alloc);
    }

    /// The `VkDeviceMemory` `alloc` lives in, to bind its buffer to at [`Allocation::offset`].
    pub(crate) fn memory(&self, alloc: &Allocation) -> vk::DeviceMemory {
        self.lock().heap.block(alloc).memory()
    }

    /// Where `alloc` is in host memory, when its block is host-visible (every such block is
    /// mapped whole).
    pub(crate) fn mapped_ptr(&self, alloc: &Allocation) -> Option<*mut u8> {
        self.lock().heap.mapped_ptr(alloc)
    }

    /// The property flags of the memory type `alloc` was placed in.
    pub(crate) fn memory_flags(&self, alloc: &Allocation) -> vk::MemoryPropertyFlags {
        self.types[alloc.memory_type() as usize]
    }

    /// The live allocations by memory type and kind, the shared blocks by type and the bytes of
    /// every block, at one instant; `None` with the breakdown off. Walks every live allocation,
    /// for a `prof.vram` checkpoint, never for the allocation path.
    pub(crate) fn breakdown(&self) -> Option<Breakdown> {
        if !self.track {
            return None;
        }
        let inner = self.lock();
        let mut grouped: Vec<Live> = Vec::new();
        for &(ty, kind, bytes) in inner.live.values() {
            match grouped.iter_mut().find(|(t, k, _)| (*t, *k) == (ty, kind)) {
                Some((_, _, sum)) => *sum += bytes,
                None => grouped.push((ty, kind, bytes)),
            }
        }
        let heap = &inner.heap;
        Some(Breakdown {
            live: grouped,
            blocks: (0..self.types.len() as u32)
                .map(|ty| heap.type_stats(ty).shared_bytes)
                .collect(),
            reserved: heap.stats().block_bytes,
        })
    }

    /// `VkDeviceMemory` blocks the heap holds, shared, personal and dedicated, by the adapter's
    /// counters of the blocks it made and has not destroyed (the heap's own `stats().blocks` is the
    /// same number: `assert_pool_consistent`). Read under the pool's lock.
    pub(crate) fn blocks(&self) -> u64 {
        self.lock().heap.backend().live_total().total() as u64
    }

    /// The open shared blocks of the memory types `counted` accepts (by type index), as (their
    /// bytes, the bytes their live allocations hold). The difference is what a live budget counts
    /// as used that no sub-allocation holds.
    pub(crate) fn open_blocks(&self, counted: impl Fn(usize) -> bool) -> (u64, u64) {
        let inner = self.lock();
        inner
            .heap
            .types()
            .filter(|&ty| counted(ty as usize))
            .map(|ty| inner.heap.type_stats(ty))
            .fold((0, 0), |(size, held), t| {
                (size + t.shared_bytes, held + t.shared_used)
            })
    }

    /// The `VkDeviceMemory` blocks the pool has made since it was: shared, personal and dedicated,
    /// whether still live or destroyed since. Opens less the change in [`Pool::blocks`] over a span
    /// are the blocks destroyed in it.
    pub(crate) fn opens(&self) -> u64 {
        self.opens.load(Ordering::Relaxed)
    }

    /// The bytes held by the empty shared blocks of the device-local memory types: the blocks a
    /// type kept when they emptied ([`BlockPolicy`]), which [`Heap::trim`] would destroy. Read
    /// under the pool's lock.
    pub(crate) fn empty_bytes(&self) -> u64 {
        let inner = self.lock();
        empty_bytes_of(&inner.heap, |ty| {
            self.types[ty as usize].contains(vk::MemoryPropertyFlags::DEVICE_LOCAL)
        })
    }

    /// The bytes of every block of the memory types `counted` accepts (by type index): shared,
    /// personal and dedicated, whether in use or empty. What those types' heaps' usage counts of
    /// this pool. Read under the pool's lock.
    pub(crate) fn block_bytes(&self, counted: impl Fn(usize) -> bool) -> u64 {
        let inner = self.lock();
        inner
            .heap
            .types()
            .filter(|&ty| counted(ty as usize))
            .map(|ty| {
                let t = inner.heap.type_stats(ty);
                t.shared_bytes + t.personal_bytes + t.dedicated_bytes
            })
            .sum()
    }

    /// Destroy every empty shared block of every memory type ([`Heap::trim`]): each type's last
    /// block and the ones `memory.retain_mib` kept. Returns their bytes. A trimmed block holds no
    /// live allocation, so the breakdown's record ([`PoolInner::live`]) has nothing in it to drop,
    /// and [`Pool::blocks`] reads the adapter's counters, which the destroy itself moves. The
    /// opens count ([`Pool::opens`]) counts blocks made, so a trim leaves it as it is.
    pub(crate) fn trim(&self) -> u64 {
        self.lock().heap.trim()
    }

    /// `f` over the heap at one instant.
    #[cfg(test)]
    pub(crate) fn inspect<R>(&self, f: impl FnOnce(&Heap<VkBackend, BlockPolicy>) -> R) -> R {
        f(&self.lock().heap)
    }
}

impl Drop for Pool {
    /// Destroy every block: the retained last block of each type, and any allocation the owner
    /// leaked.
    fn drop(&mut self) {
        let inner = self
            .inner
            .get_mut()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        // SAFETY: taken once, here, and `inner.heap` is not touched again: the pool is going away.
        let heap = unsafe { ManuallyDrop::take(&mut inner.heap) };
        heap.destroy_all();
    }
}

#[cfg(test)]
mod tests {
    use heapr::{Heap, HeapBackend, Request};
    use heapr_vulkan::VkErr;

    use super::*;

    const MIB: u64 = 1 << 20;

    /// A device whose every Vulkan call panics: a test that builds a [`Pool`] on it proves that
    /// what it does asks the driver for nothing.
    fn stub_device() -> ash::Device {
        // SAFETY: every function pointer the loader asks for is null, so `ash` fills each with
        // a function that panics on a call, and a null device handle is never dereferenced by
        // anything but those.
        unsafe { ash::Device::load_with(|_| std::ptr::null(), vk::Device::null()) }
    }

    const DL: vk::MemoryPropertyFlags = vk::MemoryPropertyFlags::DEVICE_LOCAL;
    const HOST: vk::MemoryPropertyFlags = vk::MemoryPropertyFlags::from_raw(
        vk::MemoryPropertyFlags::HOST_VISIBLE.as_raw()
            | vk::MemoryPropertyFlags::HOST_COHERENT.as_raw(),
    );
    const REBAR: vk::MemoryPropertyFlags =
        vk::MemoryPropertyFlags::from_raw(DL.as_raw() | HOST.as_raw());
    const ALL: u32 = 0b111;

    /// A discrete card's types as RADV lists them: plain VRAM (type 0, heap 0), host memory
    /// (type 1, heap 1), and the host-visible window of VRAM (type 2, heap 2), with the heaps'
    /// sizes in MiB.
    fn discrete(vram: u64, host: u64, window: u64) -> vk::PhysicalDeviceMemoryProperties {
        let mut p = vk::PhysicalDeviceMemoryProperties {
            memory_type_count: 3,
            memory_heap_count: 3,
            ..Default::default()
        };
        for (i, (flags, mib)) in [(DL, vram), (HOST, host), (REBAR, window)]
            .into_iter()
            .enumerate()
        {
            p.memory_types[i].property_flags = flags;
            p.memory_types[i].heap_index = i as u32;
            p.memory_heaps[i].size = mib * MIB;
        }
        p.memory_heaps[0].flags = vk::MemoryHeapFlags::DEVICE_LOCAL;
        p.memory_heaps[2].flags = vk::MemoryHeapFlags::DEVICE_LOCAL;
        p
    }

    fn req(size: u64, bits: u32) -> vk::MemoryRequirements {
        vk::MemoryRequirements {
            size,
            alignment: 256,
            memory_type_bits: bits,
        }
    }

    /// A pool on [`stub_device`]. Only a request the pool refuses before it makes a block is
    /// allocated from it.
    fn stub_pool(props: vk::PhysicalDeviceMemoryProperties, max_allocation_size: u64) -> Pool {
        // SAFETY: the contract's device is the stub, which has no memory: no block is made, so
        // nothing is freed, unmapped or in use by a GPU, and no call reaches it (one would panic).
        // The props are the layout the test describes, which is the one it asks about.
        unsafe {
            Pool::new(
                stub_device(),
                props,
                max_allocation_size,
                BlockSizing::default(),
                false,
            )
        }
    }

    /// What a pool asks its guard for a request, and what the pool then does, on a stub device:
    /// the commitment the guard saw, per attempt. A guard that refuses (`accept` false) stops the
    /// request before a block is made; one that accepts lets the pool go on to the checks that come
    /// before the driver, so only a request they refuse may be asked with it.
    fn guard_sees(
        pool: &Pool,
        location: Location,
        r: vk::MemoryRequirements,
        live: bool,
        accept: bool,
    ) -> (Vec<Commit>, std::result::Result<Allocation, Failed>) {
        let seen = Cell::new(Vec::new());
        let out = pool.allocate(r, location, None, live, |commit| {
            let mut all = seen.take();
            all.push(commit);
            seen.set(all);
            if accept {
                Ok(())
            } else {
                Err(be("refused by the test"))
            }
        });
        (seen.take(), out)
    }

    /// The guard is charged what the heap plans: nothing inside an open block, the whole block a
    /// request opens, whatever the request's size, the request's own size for a block of its own,
    /// and its size whatever the plan on a device without a live budget.
    #[test]
    fn the_guard_is_charged_what_the_heap_plans_to_commit() {
        let new = |block_size, request| heapr::Commit::NewBlock {
            block_size,
            request,
        };
        assert_eq!(
            charged(&heapr::Commit::InOpenBlock, MIB, true),
            Commit::InOpenBlock
        );
        assert_eq!(
            charged(&new(MAX_DEVICE_BLOCK, MIB), MIB, true),
            Commit::NewBlock {
                block: MAX_DEVICE_BLOCK,
                request: MIB
            }
        );
        assert_eq!(
            charged(&heapr::Commit::Personal(5 * MIB), 5 * MIB, true),
            Commit::Own(5 * MIB)
        );
        assert_eq!(
            charged(&heapr::Commit::Own(MIB), MIB, true),
            Commit::Own(MIB)
        );
        assert_eq!(
            charged(&heapr::Commit::Own(DEDICATED_MIN), DEDICATED_MIN, true),
            Commit::Own(DEDICATED_MIN),
            "a dedicated request of DEDICATED_MIN is charged its size"
        );
        assert_eq!(
            charged(&new(MAX_DEVICE_BLOCK, DEDICATED_MIN), DEDICATED_MIN, true),
            Commit::NewBlock {
                block: MAX_DEVICE_BLOCK,
                request: DEDICATED_MIN
            },
            "a pooled request of DEDICATED_MIN (an activation memory.act_pool_max_mib pools) is \
             charged the block it opens"
        );
        // One byte under it is not dedicated (`make_buf_ex` keeps it in the pool): when it opens a
        // block of that class, the guard is charged the block, not the request.
        assert_eq!(
            charged(
                &new(DEDICATED_MIN, DEDICATED_MIN - 1),
                DEDICATED_MIN - 1,
                true
            ),
            Commit::NewBlock {
                block: DEDICATED_MIN,
                request: DEDICATED_MIN - 1
            },
            "a request one under DEDICATED_MIN is charged the block it opens"
        );
        assert_eq!(
            charged(&heapr::Commit::InOpenBlock, MIB, false),
            Commit::Own(MIB),
            "without a live budget every request is charged its size"
        );
    }

    /// Which buffers get a dedicated block: an activation from `memory.act_pool_max_mib`, by
    /// default `DEDICATED_MIN`, so a 48 MiB activation is dedicated at the default and pooled with
    /// the setting at 64; a buffer that asks for one (KV cache, weight and arena blocks) at any
    /// size; and every other buffer from `DEDICATED_MIN`, whatever the setting.
    #[test]
    fn an_activation_is_dedicated_from_act_pool_max_mib_and_nothing_else_is() {
        use crate::tuning::tests::{fixture_tuning, fixture_tuning_env};
        let request = 48 * MIB;
        let default = fixture_tuning("unknown");
        assert_eq!(u64::from(default.act_pool_max_mib) << 20, DEDICATED_MIN);
        assert!(dedicates(PoolUse::Activations, request, &default));
        assert!(dedicates(PoolUse::Activations, DEDICATED_MIN, &default));
        assert!(!dedicates(
            PoolUse::Activations,
            DEDICATED_MIN - 1,
            &default
        ));
        let raised = fixture_tuning_env("unknown", &[("INFR_TUNE", "memory.act_pool_max_mib=64")]);
        assert_eq!(raised.act_pool_max_mib, 64, "the setting resolved");
        assert!(
            !dedicates(PoolUse::Activations, request, &raised),
            "a 48 MiB activation is pooled below 64 MiB"
        );
        assert!(!dedicates(PoolUse::Activations, 64 * MIB - 1, &raised));
        assert!(dedicates(PoolUse::Activations, 64 * MIB, &raised));
        let lowered = fixture_tuning_env("unknown", &[("INFR_TUNE", "memory.act_pool_max_mib=16")]);
        assert_eq!(lowered.act_pool_max_mib, 16, "the lowered setting resolved");
        assert!(
            dedicates(PoolUse::Activations, 16 * MIB, &lowered),
            "a 16 MiB activation dedicates when act_pool_max_mib = 16"
        );
        assert!(!dedicates(PoolUse::Activations, 16 * MIB - 1, &lowered));
        assert!(
            !dedicates(PoolUse::Other, 16 * MIB, &lowered),
            "a 16 MiB non-activation stays pooled when act_pool_max_mib = 16"
        );
        let props = discrete(8192, 8192, 256);
        let lowered_policy =
            BlockPolicy::new(&props, u64::MAX, BlockSizing::from_tuning(&lowered, true));
        let vk_policy = block_policy(&props, u64::MAX);
        for ty in 0..4 {
            for open in 0..5 {
                for req_size in [DEDICATED_MIN, 48 * MIB, 300 * MIB] {
                    assert_eq!(
                        lowered_policy.block_size(ty, open, req_size),
                        vk_policy.block_size(ty, open, req_size),
                        "act_pool_max_mib < 32 leaves BlockPolicy matching VkPolicy for >= DEDICATED_MIN: ty={ty} open={open} req={req_size}"
                    );
                }
            }
        }
        for tuning in [&default, &raised, &lowered] {
            assert!(
                dedicates(PoolUse::Dedicated, request, tuning),
                "a KV, weight or arena buffer stays dedicated"
            );
            assert!(dedicates(PoolUse::Dedicated, 1, tuning));
            assert!(
                dedicates(PoolUse::Other, request, tuning),
                "a staging or readback buffer is dedicated from DEDICATED_MIN"
            );
            assert!(!dedicates(PoolUse::Other, DEDICATED_MIN - 1, tuning));
        }
    }

    /// A 48 MiB activation that `memory.act_pool_max_mib` = 64 pools, and one of exactly
    /// `DEDICATED_MIN`, opens a shared block of at least its size, not a personal one, at the
    /// default schedule (whose first block is 4 MiB) and under a maximum below the request; the
    /// guard is charged that block, as for any shared request; and once freed the block stays
    /// open, so the next one lands in it and commits nothing. A request below `DEDICATED_MIN`
    /// bigger than the next block is still personal.
    #[test]
    fn a_pooled_large_activation_opens_a_shared_block_and_is_charged_it() {
        use crate::tuning::tests::fixture_tuning_env;
        let props = discrete(8192, 8192, 256);
        for (tune, request) in [
            "memory.act_pool_max_mib=64",
            "memory.act_pool_max_mib=64,memory.block_max_mib=16",
        ]
        .into_iter()
        .flat_map(|tune| [(tune, DEDICATED_MIN), (tune, 48 * MIB)])
        {
            let tuning = fixture_tuning_env("unknown", &[("INFR_TUNE", tune)]);
            let tune = format!("{tune}, {} MiB", request / MIB);
            assert!(!dedicates(PoolUse::Activations, request, &tuning), "{tune}");
            let mut h = Heap::new(
                MockBackend,
                BlockPolicy::new(&props, u64::MAX, BlockSizing::from_tuning(&tuning, true)),
            );
            let shared = Request::<MockBackend>::shared(0, request, 256);
            let plan = h.plan(&shared).unwrap();
            let heapr::Commit::NewBlock { block_size, .. } = plan else {
                panic!("{tune}: a pooled activation is not a new shared block: {plan:?}");
            };
            assert!(block_size >= request, "{tune}: {block_size}");
            assert_eq!(
                charged(&plan, request, true),
                Commit::NewBlock {
                    block: block_size,
                    request
                },
                "{tune}: charged the block it opens"
            );
            let first = h.alloc(&shared, |_| Ok::<(), ()>(())).unwrap();
            assert_eq!(first.kind(), AllocationKind::Shared, "{tune}");
            h.free(first);
            assert_eq!(
                h.type_stats(0).shared_blocks,
                1,
                "{tune}: the block stays open"
            );
            let plan = h.plan(&shared).unwrap();
            assert_eq!(plan, heapr::Commit::InOpenBlock, "{tune}");
            assert_eq!(charged(&plan, request, true), Commit::InOpenBlock, "{tune}");
        }
        let h = Heap::new(
            MockBackend,
            BlockPolicy::new(&props, u64::MAX, BlockSizing::default()),
        );
        assert_eq!(
            h.plan(&Request::<MockBackend>::shared(0, DEDICATED_MIN - 1, 256)),
            Ok(heapr::Commit::Personal(DEDICATED_MIN - 1)),
            "below DEDICATED_MIN a request bigger than the next block is personal, as before"
        );
        assert_eq!(
            h.plan(&Request::<MockBackend>::shared(0, DEDICATED_MIN, 256)),
            Ok(heapr::Commit::Personal(DEDICATED_MIN)),
            "at the default act_pool_max_bytes == DEDICATED_MIN, a >= DEDICATED_MIN request \
             bigger than the next block is personal, matching VkPolicy"
        );
        assert_eq!(
            h.plan(&Request::<MockBackend>::shared(0, 64 * MIB + 256, 256)),
            Ok(heapr::Commit::Personal(64 * MIB + 256)),
            "at the default, a 64 MiB + 256 B pooled request gets a personal block, not a kept \
             shared block"
        );
    }

    /// The guard's own thresholds: nothing inside an open block is checked, nor a commitment below
    /// `VRAM_GUARD_MIN_ALLOC`, but a block a small request opens is, whatever the request's size,
    /// unless the block is the request's own size (a small one is then let through too).
    #[test]
    fn the_guard_checks_a_block_a_small_request_opens() {
        assert_eq!(Commit::InOpenBlock.checked(), None);
        assert_eq!(Commit::Own(VRAM_GUARD_MIN_ALLOC - 1).checked(), None);
        assert_eq!(
            Commit::Own(VRAM_GUARD_MIN_ALLOC).checked(),
            Some(VRAM_GUARD_MIN_ALLOC)
        );
        let opens = Commit::NewBlock {
            block: MIN_DEVICE_BLOCK,
            request: VRAM_GUARD_MIN_ALLOC - 1,
        };
        assert_eq!(opens.checked(), Some(MIN_DEVICE_BLOCK));
        let fitted = Commit::NewBlock {
            block: VRAM_GUARD_MIN_ALLOC - 1,
            request: VRAM_GUARD_MIN_ALLOC - 1,
        };
        assert_eq!(
            fitted.checked(),
            None,
            "a right-sized block below the minimum"
        );
    }

    /// The guard's decision (`admits`, which `VulkanBackend::check_vram_commit` makes) sees what
    /// is committed: inside an open block a request is admitted with less room left than its size
    /// (even with none) and without reading the budget; a request that opens a block is admitted
    /// only when the whole block fits, so with room between the request and the block it is
    /// refused. The device tests `a_pooled_buffer_in_an_open_block_is_admitted_below_its_size` and
    /// `a_pooled_buffer_that_opens_a_block_is_refused_by_the_guard` drive the same decision
    /// through `make_buf_ex`, the second with the pool's re-plan on a refusal
    /// ([`allocate_fitted`]) on top of it.
    #[test]
    fn a_commit_is_admitted_by_what_it_opens() {
        let budget = 8 * MAX_DEVICE_BLOCK;
        let request = 2 * MIB;
        let admitted = |c: Commit, room: u64| admits(c, || (budget - room, budget));
        let unread = || -> (u64, u64) { panic!("an unchecked commitment read the budget") };
        assert!(admits(Commit::InOpenBlock, unread));
        assert!(admits(Commit::Own(VRAM_GUARD_MIN_ALLOC - 1), unread));
        assert!(admitted(Commit::InOpenBlock, request - 1));
        assert!(admitted(Commit::InOpenBlock, 0));
        let new = Commit::NewBlock {
            block: MAX_DEVICE_BLOCK,
            request,
        };
        assert!(admitted(new, MAX_DEVICE_BLOCK));
        assert!(!admitted(new, MAX_DEVICE_BLOCK - 1));
        assert!(
            !admitted(new, request),
            "room for the request but not its block"
        );
        assert!(admitted(Commit::Own(DEDICATED_MIN), DEDICATED_MIN));
        assert!(!admitted(Commit::Own(DEDICATED_MIN), DEDICATED_MIN - 1));
        assert!(!fits_budget(u64::MAX, 1, budget), "saturates, never wraps");
    }

    /// The first block a type opens is the schedule's minimum and the guard is told the whole
    /// block, and after refusing it a block the request's size ([`allocate_fitted`]): a fresh pool
    /// on a stub device refuses at the guard, so no block is made.
    #[test]
    fn a_request_that_opens_a_block_asks_the_guard_for_the_block() {
        let pool = stub_pool(discrete(8192, 8192, 256), u64::MAX);
        let (seen, out) = guard_sees(&pool, Location::GpuOnly, req(MIB, ALL), true, false);
        assert_eq!(
            seen,
            [
                Commit::NewBlock {
                    block: MIN_DEVICE_BLOCK,
                    request: MIB
                },
                Commit::NewBlock {
                    block: MIB,
                    request: MIB
                }
            ],
            "the block the schedule opens, refused, then a block the request's size"
        );
        let failed = out.expect_err("the test's guard refuses");
        assert!(failed.retry, "a refusal is worth a retry after a release");
        assert!(failed.error.to_string().contains("refused by the test"));
        // A request larger than the block it would open gets one of its own, charged its size.
        let (seen, _) = guard_sees(
            &pool,
            Location::GpuOnly,
            req(MIN_DEVICE_BLOCK + 1, ALL),
            true,
            false,
        );
        assert_eq!(seen, [Commit::Own(MIN_DEVICE_BLOCK + 1)]);
        // A host-visible type's block is the host schedule's.
        let (seen, _) = guard_sees(&pool, Location::GpuToCpu, req(MIB, ALL), true, false);
        assert_eq!(
            seen,
            [
                Commit::NewBlock {
                    block: MIN_HOST_BLOCK,
                    request: MIB
                },
                Commit::NewBlock {
                    block: MIB,
                    request: MIB
                }
            ]
        );
    }

    /// A refusal by the guard leaves no block, however the request is placed: a stub device makes
    /// none (its every driver call panics), so a refusal that went on to make one would panic, and
    /// the count the KV check reads, the heap's stats and its types are as they were.
    #[test]
    fn a_refused_request_leaves_the_heap_as_it_was() {
        let pool = stub_pool(discrete(8192, 8192, 256), u64::MAX);
        let books = || {
            pool.inspect(|heap| {
                (
                    heap.stats(),
                    heap.types()
                        .map(|ty| heap.type_stats(ty))
                        .collect::<Vec<_>>(),
                )
            })
        };
        let before = (books(), pool.blocks());
        assert_eq!(before.1, 0, "a fresh pool holds no block");
        // A request that opens a block is asked about it and then about a block its own size; one
        // that gets a block of its own is asked once.
        for (location, size, asked) in [
            (Location::GpuOnly, MIB, 2),
            (Location::GpuOnly, MIN_DEVICE_BLOCK + 1, 1),
            (Location::CpuToGpu, MIB, 2),
            (Location::GpuToCpu, MIB, 2),
        ] {
            let (seen, out) = guard_sees(&pool, location, req(size, ALL), true, false);
            assert_eq!(seen.len(), asked, "{location:?} {size} B: {seen:?}");
            assert!(out.is_err(), "{location:?} {size} B: refused");
            assert_eq!(
                (books(), pool.blocks()),
                before,
                "{location:?} {size} B: a refusal changed the heap"
            );
        }
    }

    /// The shared-block cap: a block is never above `maxMemoryAllocationSize`, so a request above
    /// it is a block of its own, while a dedicated block is its buffer's size, uncapped.
    #[test]
    fn a_shared_block_is_capped_at_the_allocation_limit_and_a_dedicated_one_is_not() {
        let cap = 6 * MIB;
        let props = discrete(8192, 8192, 256);
        let heap = || {
            Heap::new(
                MockBackend,
                BlockPolicy::new(&props, cap, BlockSizing::default()),
            )
        };
        // Open blocks double 4, 8, ... MiB: the second block of a type would be 8 MiB, which the
        // cap holds to 6 MiB.
        let mut h = heap();
        let first = h
            .alloc(&Request::<MockBackend>::shared(0, 4 * MIB, 256), |_| {
                Ok::<(), ()>(())
            })
            .unwrap();
        assert_eq!(
            h.plan(&Request::<MockBackend>::shared(0, 6 * MIB, 256)),
            Ok(heapr::Commit::NewBlock {
                block_size: cap,
                request: 6 * MIB
            }),
            "a second block is capped"
        );
        assert_eq!(
            h.plan(&Request::<MockBackend>::shared(0, 6 * MIB + 1, 256)),
            Ok(heapr::Commit::Personal(6 * MIB + 1)),
            "a request above the cap is a block of its own, its own size"
        );
        assert_eq!(
            h.plan(&Request::<MockBackend>::dedicated(0, 100 * MIB, ())),
            Ok(heapr::Commit::Own(100 * MIB)),
            "a dedicated block is not capped"
        );
        h.free(first);
    }

    /// The schedule: 4 MiB doubling to 256 MiB for a device-local type and to 64 MiB for a
    /// host-visible one, as gpu-allocator was configured, whatever heap a type is in.
    #[test]
    fn the_block_schedule_is_infrs_gpu_allocator_schedule() {
        use heapr::Policy;
        let policy = BlockPolicy::new(
            &discrete(8192, 8192, 8192),
            u64::MAX,
            BlockSizing::default(),
        );
        let mib = |ty| -> Vec<u64> { (0..10).map(|n| policy.block_size(ty, n, 1) / MIB).collect() };
        assert_eq!(mib(0), [4, 8, 16, 32, 64, 128, 256, 256, 256, 256]);
        assert_eq!(mib(1), [4, 8, 16, 32, 64, 64, 64, 64, 64, 64]);
        assert_eq!(
            mib(2),
            mib(1),
            "a host-visible device-local type is a host type"
        );
    }

    /// A type keeps its last emptied block and no other: after everything is freed, every type
    /// that was used still holds exactly one empty block.
    #[test]
    fn a_used_type_keeps_one_empty_block_and_no_more() {
        let props = discrete(8192, 8192, 256);
        let mut h = Heap::new(
            MockBackend,
            BlockPolicy::new(&props, u64::MAX, BlockSizing::default()),
        );
        let mut live = Vec::new();
        for ty in 0..3 {
            for _ in 0..12 {
                live.push(
                    h.alloc(&Request::<MockBackend>::shared(ty, 3 * MIB, 256), |_| {
                        Ok::<(), ()>(())
                    })
                    .unwrap(),
                );
            }
        }
        assert!(h.type_stats(0).shared_blocks > 1, "the type grew");
        for a in live {
            h.free(a);
        }
        for ty in 0..3 {
            let s = h.type_stats(ty);
            assert_eq!((s.shared_blocks, s.empty_blocks), (1, 1), "type {ty}");
        }
        assert_eq!(h.stats().blocks, 3, "one per used type");
    }

    /// The pool's own policy at the resolved defaults is `heapr_vulkan`'s, on every device the
    /// tuning fixtures describe: the same block size for every memory type, open count and
    /// request (including `>= DEDICATED_MIN`, since `act_pool_max_bytes == DEDICATED_MIN` leaves
    /// the pooled-large-activation range empty), and the same keep-or-destroy answer for every
    /// emptied block, on a layout with room, one with a heap small enough to cap the blocks, and
    /// under an allocation limit. A retention budget set on a device without a live memory budget
    /// is the default too.
    #[test]
    fn the_default_block_policy_answers_as_vkpolicy() {
        use crate::tuning::tests::{fixture_tuning, fixture_tuning_env, fixtures};
        let layouts = [
            (discrete(8192, 8192, 256), u64::MAX),
            (discrete(3, 1024, 48), u64::MAX),
            (discrete(8192, 8192, 8192), 6 * MIB),
        ];
        let mut sizings: Vec<(String, BlockSizing)> = fixtures()
            .into_iter()
            .map(|(id, _)| {
                let sizing = BlockSizing::from_tuning(&fixture_tuning(&id), true);
                (id, sizing)
            })
            .collect();
        let unbudgeted = fixture_tuning_env("unknown", &[("INFR_TUNE", "memory.retain_mib=512")]);
        assert_eq!(unbudgeted.retain_mib, 512, "the setting resolved");
        sizings.push((
            "unknown, retain_mib=512, no live budget".into(),
            BlockSizing::from_tuning(&unbudgeted, false),
        ));
        assert!(sizings.len() > 2, "the fixtures were read");
        let mut asked = 0;
        for (id, sizing) in &sizings {
            for (props, max) in &layouts {
                let ours = BlockPolicy::new(props, *max, *sizing);
                let theirs = block_policy(props, *max);
                for ty in 0..4 {
                    for open in 0..10 {
                        for request in [
                            1,
                            MIB,
                            5 * MIB,
                            DEDICATED_MIN - 1,
                            DEDICATED_MIN,
                            64 * MIB + 256,
                            300 * MIB,
                        ] {
                            assert_eq!(
                                ours.block_size(ty, open, request),
                                theirs.block_size(ty, open, request),
                                "{id}: block_size({ty}, {open}, {request})"
                            );
                            asked += 1;
                        }
                    }
                    for block in [4 * MIB, 256 * MIB] {
                        for open in [0, 1, 2, 5] {
                            for empty in [0, block, 64 * MIB, 2 * block, u64::MAX] {
                                assert_eq!(
                                    ours.retain_empty(ty, block, open, empty),
                                    theirs.retain_empty(ty, block, open, empty),
                                    "{id}: retain_empty({ty}, {block}, {open}, {empty})"
                                );
                                asked += 1;
                            }
                        }
                    }
                }
            }
        }
        assert!(asked > 0);
    }

    /// The three tunables reach the policy: set away from their defaults through `INFR_TUNE`,
    /// they move the schedule of a type that is not host-visible and set the retention budget,
    /// while the host-visible types (host memory and the ReBAR window) keep their 4 to 64 MiB
    /// schedule and only their last block.
    #[test]
    fn the_tuned_block_sizes_and_retention_reach_the_policy() {
        use crate::tuning::tests::fixture_tuning_env;
        let tuning = fixture_tuning_env(
            "unknown",
            &[(
                "INFR_TUNE",
                "memory.block_min_mib=8,memory.block_max_mib=64,memory.retain_mib=96",
            )],
        );
        let sizing = BlockSizing::from_tuning(&tuning, true);
        assert_eq!(
            sizing,
            BlockSizing {
                device_min: 8 * MIB,
                device_max: 64 * MIB,
                retain_bytes: 96 * MIB,
                act_pool_max_bytes: DEDICATED_MIN,
            }
        );
        let policy = BlockPolicy::new(&discrete(8192, 8192, 8192), u64::MAX, sizing);
        let mib = |ty| -> Vec<u64> { (0..8).map(|n| policy.block_size(ty, n, 1) / MIB).collect() };
        assert_eq!(
            mib(0),
            [8, 16, 32, 64, 64, 64, 64, 64],
            "the tuned schedule"
        );
        for ty in [1, 2] {
            assert_eq!(
                mib(ty),
                [4, 8, 16, 32, 64, 64, 64, 64],
                "host-visible type {ty}"
            );
        }
        assert!(
            policy.retain_empty(0, 8 * MIB, 3, 96 * MIB),
            "within the budget"
        );
        assert!(!policy.retain_empty(0, 8 * MIB, 3, 96 * MIB + 1), "past it");
        for ty in [1, 2] {
            assert!(
                !policy.retain_empty(ty, 8 * MIB, 3, 8 * MIB),
                "type {ty} keeps none"
            );
            assert!(policy.retain_empty(ty, 8 * MIB, 1, 8 * MIB), "but its last");
        }
    }

    /// With a retention budget, a device-local type that is not host-visible keeps its emptied
    /// blocks while their bytes fit the budget; host memory and the device-local host-visible
    /// window (ReBAR) still keep only their last; and heapr's `trim` destroys every empty block
    /// and leaves none for `empty_bytes_of` to count. At the default (no budget) the same frees
    /// leave one block per type, which is what makes the test fail against keep-last-only.
    #[test]
    fn a_retention_budget_keeps_emptied_blocks_and_trim_destroys_them() {
        let props = discrete(8192, 8192, 256);
        let device_local = |ty: u32| {
            props.memory_types[ty as usize]
                .property_flags
                .contains(vk::MemoryPropertyFlags::DEVICE_LOCAL)
        };
        let run = |retain_bytes: u64| {
            let sizing = BlockSizing {
                retain_bytes,
                ..BlockSizing::default()
            };
            let mut h = Heap::new(MockBackend, BlockPolicy::new(&props, u64::MAX, sizing));
            let mut live = Vec::new();
            for ty in [0, 1, 2] {
                for _ in 0..12 {
                    live.push(
                        h.alloc(&Request::<MockBackend>::shared(ty, 3 * MIB, 256), |_| {
                            Ok::<(), ()>(())
                        })
                        .unwrap(),
                    );
                }
            }
            // Blocks of 4, 8, 16 and 32 MiB in each type, 60 MiB of them.
            for ty in [0, 1, 2] {
                assert_eq!(h.type_stats(ty).shared_bytes, 60 * MIB, "type {ty}");
            }
            for a in live {
                h.free(a);
            }
            h
        };

        // Freed in the order they were made, the 4, 8 and 16 MiB blocks empty first and fit the
        // budget together (28 MiB); the 32 MiB block, emptied last, would take the type's empty
        // bytes to 60 MiB and is destroyed, though it is the last to empty.
        let budget = 32 * MIB;
        let mut h = run(budget);
        let kept = h.type_stats(0);
        assert_eq!(
            (kept.shared_blocks, kept.empty_blocks, kept.shared_bytes),
            (3, 3, 28 * MIB),
            "the device-local type kept what fits the budget"
        );
        for (ty, what) in [(1, "host memory"), (2, "the ReBAR window")] {
            let s = h.type_stats(ty);
            assert_eq!(
                (s.shared_blocks, s.empty_blocks, s.shared_bytes),
                (1, 1, 32 * MIB),
                "{what} keeps its last block only"
            );
        }
        assert_eq!(
            empty_bytes_of(&h, device_local),
            (28 + 32) * MIB,
            "the device-local types' empty blocks: type 0's kept ones and the window's last"
        );
        let all_empty: u64 = h.types().map(|ty| h.empty_bytes(ty)).sum();
        assert_eq!(h.trim(), all_empty, "trim frees every empty block");
        assert_eq!(h.stats().blocks, 0, "nothing is left after a trim");
        assert_eq!(empty_bytes_of(&h, device_local), 0);

        let h = run(0);
        for ty in [0, 1, 2] {
            let s = h.type_stats(ty);
            assert_eq!((s.shared_blocks, s.empty_blocks), (1, 1), "type {ty}");
        }
        assert_eq!(
            empty_bytes_of(&h, device_local),
            2 * 32 * MIB,
            "without a budget each device-local type keeps its last block, the 32 MiB one"
        );
    }

    /// The pool counts a block for every plan that makes one, shared, personal and dedicated, and
    /// none for a range of an open block or a request that fails; an allocation that is tried
    /// twice (a `CpuToGpu` fallback) counts the plan of the attempt that landed, once.
    #[test]
    fn the_opens_count_takes_every_block_made_and_a_fallback_once() {
        let props = discrete(8192, 8192, 256);
        let mut h = Heap::new(
            MockBackend,
            BlockPolicy::new(&props, u64::MAX, BlockSizing::default()),
        );
        let mut alloc = |req: Request<MockBackend>| {
            opening(|saw| {
                h.alloc(&req, |plan| {
                    saw(plan);
                    Ok::<(), ()>(())
                })
            })
        };
        let (first, opened) = alloc(Request::shared(0, MIB, 256));
        assert!(opened, "a new shared block");
        let (_, opened) = alloc(Request::shared(0, MIB, 256));
        assert!(!opened, "a range of the open block");
        // Past the 8 MiB block a type with one block open would open next.
        let (personal, opened) = alloc(Request::shared(0, 9 * MIB, 256));
        assert_eq!(personal.unwrap().kind(), AllocationKind::Personal);
        assert!(opened, "a personal block");
        let (dedicated, opened) = alloc(Request::dedicated(0, MIB, ()));
        assert_eq!(dedicated.unwrap().kind(), AllocationKind::Dedicated);
        assert!(opened, "a dedicated block");
        assert!(first.is_ok());

        // Two attempts, as `heapr_vulkan::allocate` makes for a `CpuToGpu` request whose first
        // type fails after its plan: only the one that landed is counted.
        let new_block = heapr::Commit::NewBlock {
            block_size: 4 * MIB,
            request: MIB,
        };
        let (out, opened) = opening(|saw| {
            saw(&new_block);
            saw(&heapr::Commit::InOpenBlock);
            Ok::<_, ()>(())
        });
        assert!(out.is_ok() && !opened, "the landed attempt opened nothing");
        let (_, opened) = opening(|saw| {
            saw(&heapr::Commit::InOpenBlock);
            saw(&heapr::Commit::Personal(MIB));
            Ok::<_, ()>(())
        });
        assert!(opened, "the landed attempt made a block, counted once");
        let (_, opened) = opening(|saw| {
            saw(&new_block);
            Err::<(), _>(())
        });
        assert!(!opened, "a failed allocation made nothing");
    }

    /// A block of its own is destroyed when its allocation is freed, and kept by no type.
    #[test]
    fn a_personal_or_dedicated_block_goes_when_its_allocation_does() {
        let props = discrete(8192, 8192, 256);
        let mut h = Heap::new(
            MockBackend,
            BlockPolicy::new(&props, u64::MAX, BlockSizing::default()),
        );
        let ok = |_: &heapr::Commit| Ok::<(), ()>(());
        let personal = h
            .alloc(&Request::<MockBackend>::shared(0, 5 * MIB, 256), ok)
            .unwrap();
        let dedicated = h
            .alloc(&Request::<MockBackend>::dedicated(0, MIB, ()), ok)
            .unwrap();
        assert_eq!(h.stats().blocks, 2);
        h.free(personal);
        h.free(dedicated);
        assert_eq!(h.stats().blocks, 0);
    }

    /// The heap, the commitments the guard saw and the outcome of [`fitted`].
    type Fitted<B> = (
        Heap<B, BlockPolicy>,
        Vec<Commit>,
        std::result::Result<Allocation, HeapErr<<B as HeapBackend>::Err, Error>>,
    );

    /// What `allocate_fitted` does for one request on a heap of `backend`, behind a guard
    /// that admits a block of at most `room` bytes: the commitments the guard saw, in order, and
    /// the outcome. The schedule opens `schedule` for the type's first block.
    fn fitted<B: HeapBackend<DedicatedTo = ()>>(
        backend: B,
        schedule: u64,
        room: u64,
        request: u64,
        live: bool,
    ) -> Fitted<B> {
        let sizing = BlockSizing {
            device_min: schedule,
            device_max: schedule,
            ..BlockSizing::default()
        };
        fitted_with(backend, sizing, room, request, live)
    }

    /// [`fitted`] at the block `sizing`.
    fn fitted_with<B: HeapBackend<DedicatedTo = ()>>(
        backend: B,
        sizing: BlockSizing,
        room: u64,
        request: u64,
        live: bool,
    ) -> Fitted<B> {
        let mut heap = Heap::new(
            backend,
            BlockPolicy::new(&discrete(8192, 8192, 256), u64::MAX, sizing),
        );
        let mut asked = Vec::new();
        let out = allocate_fitted(
            &mut heap,
            request,
            live,
            &mut |_| {},
            |commit| {
                asked.push(commit);
                if commit.bytes() <= room {
                    Ok(())
                } else {
                    Err(be("refused by the test"))
                }
            },
            |heap, admit| heap.alloc(&Request::<B>::shared(0, request, 256), admit),
        );
        (heap, asked, out)
    }

    fn fit_flag<B: HeapBackend>(heap: &Heap<B, BlockPolicy>) -> bool {
        heap.policy().fit_request.load(Ordering::Relaxed)
    }

    /// Near the budget a block is sized to the request: the schedule opens 128 MiB, the guard
    /// refuses it and admits 24 MiB, and the request lands in a 24 MiB shared block, asked about
    /// the 128 MiB block first and then about the 24 MiB one.
    #[test]
    fn near_the_budget_a_block_is_sized_to_the_request() {
        let (heap, asked, out) = fitted(MockBackend, 128 * MIB, 64 * MIB, 24 * MIB, true);
        let alloc = out.expect("the right-sized block fits the room");
        assert_eq!(
            asked,
            [
                Commit::NewBlock {
                    block: 128 * MIB,
                    request: 24 * MIB
                },
                Commit::NewBlock {
                    block: 24 * MIB,
                    request: 24 * MIB
                },
            ]
        );
        assert_eq!(alloc.kind(), AllocationKind::Shared, "not a personal block");
        let stats = heap.type_stats(0);
        assert_eq!(
            (
                stats.shared_blocks,
                stats.shared_bytes,
                stats.personal_blocks
            ),
            (1, 24 * MIB, 0)
        );
        assert!(!fit_flag(&heap), "the flag is cleared after a success");
        // The block counts as open, and the flag no longer answers the request.
        assert_eq!(heap.open_blocks(0), 1);
        assert_eq!(
            heap.plan(&Request::<MockBackend>::shared(0, 30 * MIB, 256)),
            Ok(heapr::Commit::NewBlock {
                block_size: 128 * MIB,
                request: 30 * MIB
            })
        );
        // With room for the schedule's block there is no second attempt.
        let (_, asked, out) = fitted(MockBackend, 128 * MIB, 128 * MIB, 24 * MIB, true);
        assert!(out.is_ok());
        assert_eq!(asked.len(), 1, "{asked:?}");
    }

    /// A request that does not fit at all is refused after exactly one re-plan, whose refusal is
    /// the one returned, and nothing is opened.
    #[test]
    fn a_request_that_does_not_fit_is_replanned_exactly_once() {
        let (heap, asked, out) = fitted(MockBackend, 128 * MIB, 16 * MIB, 24 * MIB, true);
        assert!(matches!(out, Err(HeapErr::Refused(_))), "{out:?}");
        assert_eq!(
            asked,
            [
                Commit::NewBlock {
                    block: 128 * MIB,
                    request: 24 * MIB
                },
                Commit::NewBlock {
                    block: 24 * MIB,
                    request: 24 * MIB
                },
            ],
            "the schedule's block, then the request's, and no more"
        );
        assert_eq!(heap.stats().blocks, 0, "nothing was opened");
        assert!(!fit_flag(&heap), "the flag is cleared after a refusal");
    }

    /// A refusal a smaller block cannot cure is returned at once: a block already the request's
    /// size, a block of its own (personal or without a live budget, where the guard is charged the
    /// request's size whatever the plan), and a request that is not refused at all.
    #[test]
    fn a_refusal_a_smaller_block_cannot_cure_is_not_replanned() {
        // The block the schedule opens is the request: nothing smaller to ask for.
        let (_, asked, out) = fitted(MockBackend, 24 * MIB, 16 * MIB, 24 * MIB, true);
        assert!(out.is_err());
        assert_eq!(asked.len(), 1, "{asked:?}");
        // Bigger than the schedule's block: a personal block, charged its size.
        let (_, asked, out) = fitted(MockBackend, 16 * MIB, 16 * MIB, 24 * MIB, true);
        assert!(out.is_err());
        assert_eq!(asked, [Commit::Own(24 * MIB)]);
        // Without a live budget every request is charged its size, whatever block it opens.
        let (_, asked, out) = fitted(MockBackend, 128 * MIB, 16 * MIB, 24 * MIB, false);
        assert!(out.is_err());
        assert_eq!(asked, [Commit::Own(24 * MIB)]);
    }

    /// A backend that cannot make a block.
    struct NoMemory;

    impl HeapBackend for NoMemory {
        type Block = u64;
        type Err = &'static str;
        type DedicatedTo = ();

        fn create_block(
            &mut self,
            _: u32,
            _: u64,
            _: heapr::BlockKind<'_, ()>,
        ) -> std::result::Result<u64, Self::Err> {
            Err("no memory")
        }

        fn destroy_block(&mut self, _: u64) {}

        fn mapped_ptr(&self, _: &u64) -> Option<*mut u8> {
            None
        }
    }

    /// The flag answers the request only inside the re-plan: it is clear after the re-plan fails
    /// in the backend, as after one that is refused or lands.
    #[test]
    fn the_fit_flag_is_cleared_after_a_backend_error() {
        let (heap, asked, out) = fitted(NoMemory, 128 * MIB, 64 * MIB, 24 * MIB, true);
        assert!(
            matches!(out, Err(HeapErr::Backend("no memory"))),
            "the re-plan reached the backend: {out:?}"
        );
        assert_eq!(asked.len(), 2, "{asked:?}");
        assert!(!fit_flag(&heap), "the flag is cleared after an error");
        let policy = heap.policy();
        assert_eq!(policy.block_size(0, 0, 24 * MIB), 128 * MIB);
    }

    /// The flag is set while the re-plan runs and cleared when that panics, so the poisoned lock
    /// the pool recovers from does not leave the policy answering every request with its own size.
    #[test]
    fn the_fit_flag_is_cleared_when_the_replan_panics() {
        let props = discrete(8192, 8192, 256);
        let sizing = BlockSizing {
            device_min: 128 * MIB,
            device_max: 128 * MIB,
            ..BlockSizing::default()
        };
        let mut heap = Heap::new(MockBackend, BlockPolicy::new(&props, u64::MAX, sizing));
        let flag = Arc::clone(&heap.policy().fit_request);
        let asked = Cell::new(0);
        let panicked = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            allocate_fitted(
                &mut heap,
                24 * MIB,
                true,
                &mut |_| {},
                |_| {
                    asked.set(asked.get() + 1);
                    if asked.get() == 1 {
                        return Err(be("refused by the test"));
                    }
                    assert!(flag.load(Ordering::Relaxed), "set while the re-plan runs");
                    panic!("inside the re-plan");
                },
                |heap, admit| heap.alloc(&Request::<MockBackend>::shared(0, 24 * MIB, 256), admit),
            )
        }));
        assert!(panicked.is_err());
        assert_eq!(asked.get(), 2, "the panic was the re-plan's");
        assert!(!fit_flag(&heap), "the flag is cleared after a panic");
    }

    /// A right-sized block is an open block like any other, so the schedule goes on from it: with
    /// a minimum below the maximum, the block the type opens next is the schedule's second, not
    /// its first again.
    #[test]
    fn a_right_sized_block_advances_the_schedule() {
        let sizing = BlockSizing {
            device_min: 128 * MIB,
            device_max: 256 * MIB,
            ..BlockSizing::default()
        };
        let (heap, asked, out) = fitted_with(MockBackend, sizing, 64 * MIB, 24 * MIB, true);
        assert!(out.is_ok());
        assert_eq!(asked.len(), 2, "{asked:?}");
        let next = Request::<MockBackend>::shared(0, 30 * MIB, 256);
        assert_eq!(
            heap.plan(&next),
            Ok(heapr::Commit::NewBlock {
                block_size: 256 * MIB,
                request: 30 * MIB
            }),
            "the block after a right-sized one is the schedule's second"
        );
    }

    /// `HeapTooSmall` is final: nothing a retry does differs from the first attempt, so
    /// `try_after_release` does not give memory back for it, and every other failure is retried
    /// once memory has been released.
    #[test]
    fn a_request_the_heap_cannot_hold_is_not_retried_after_a_release() {
        let attempts = Cell::new(0);
        let released = Cell::new(0);
        let run = |fail: fn() -> Failed| {
            attempts.set(0);
            released.set(0);
            try_after_release(
                || {
                    attempts.set(attempts.get() + 1);
                    Err::<(), _>(fail())
                },
                || {
                    released.set(released.get() + 1);
                    1
                },
            )
            .unwrap_err();
            (attempts.get(), released.get())
        };
        assert_eq!(
            run(|| HeapErr::Backend(VkErr::HeapTooSmall).into()),
            (1, 0),
            "too small for its heap: one attempt, nothing released"
        );
        assert_eq!(
            run(|| HeapErr::Backend(VkErr::OutOfMemory).into()),
            (2, 1),
            "out of memory: released and tried once more"
        );
        assert_eq!(
            run(|| HeapErr::Refused(be("budget")).into()),
            (2, 1),
            "the guard's refusal: released and tried once more"
        );
        assert_eq!(run(|| be("create_buffer failed").into()), (2, 1));
        // Nothing to release, nothing to retry.
        let attempts = Cell::new(0);
        let out = try_after_release(
            || {
                attempts.set(attempts.get() + 1);
                Err::<(), _>(Failed::from(be("x")))
            },
            || 0,
        );
        assert!(out.is_err());
        assert_eq!(attempts.get(), 1);
        // A success is returned as it is, with nothing released.
        let out = try_after_release(|| Ok::<_, Failed>(7), || panic!("released after success"));
        assert_eq!(out.unwrap(), 7);
    }

    /// Departure from gpu-allocator, a request no heap holds: a `CpuToGpu` request bigger than
    /// the BAR window falls back to host memory (the MX550's staging ring), and one bigger than
    /// the host heap too is refused as too small, with no call to the driver (the stub device
    /// panics on any) and no retry.
    #[test]
    fn an_oversized_cpu_to_gpu_fallback_is_refused_without_a_driver_call() {
        // A 256 MiB window, 1 GiB of host memory.
        let pool = stub_pool(discrete(8192, 1024, 256), u64::MAX);
        // Only the fallback is attempted: the first type's heap is too small, which needs no
        // attempt to know. It asks the guard (at default `act_pool_max_bytes == DEDICATED_MIN`,
        // an oversized shared request plans a personal block, charged its size) and is refused by
        // the backend before the driver is called.
        for live in [false, true] {
            let (seen, out) =
                guard_sees(&pool, Location::CpuToGpu, req(2048 * MIB, ALL), live, true);
            assert_eq!(seen, [Commit::Own(2048 * MIB)], "live budget: {live}");
            let failed = out.expect_err("2 GiB fits neither heap");
            assert!(!failed.retry);
            assert!(
                failed
                    .error
                    .to_string()
                    .contains("bigger than the memory heap"),
                "{}",
                failed.error
            );
        }
    }

    /// Departure from gpu-allocator, a block over its heap: the block a type opens is capped at the
    /// heap holding it, so a request that fits a 3 MiB heap is sub-allocated from a 3 MiB block,
    /// not a 4 MiB one the driver would refuse. The guard is told that block, on a stub device.
    #[test]
    fn a_block_is_capped_at_its_heap() {
        let pool = stub_pool(discrete(3, 8192, 256), u64::MAX);
        let (seen, _) = guard_sees(&pool, Location::GpuOnly, req(2 * MIB, 0b001), true, false);
        // The guard refuses it, and is then asked about a block the request's size, which it
        // refuses too.
        assert_eq!(
            seen,
            [
                Commit::NewBlock {
                    block: 3 * MIB,
                    request: 2 * MIB
                },
                Commit::NewBlock {
                    block: 2 * MIB,
                    request: 2 * MIB
                }
            ]
        );
        // And a request bigger than the heap is refused as too small, without asking the guard.
        let (seen, out) = guard_sees(&pool, Location::GpuOnly, req(4 * MIB, 0b001), true, true);
        assert!(seen.is_empty());
        assert!(!out.expect_err("bigger than the heap").retry);
    }

    /// A type no buffer accepts is refused before the guard is asked.
    #[test]
    fn a_buffer_no_memory_type_takes_is_refused_before_the_guard() {
        let pool = stub_pool(discrete(8192, 8192, 256), u64::MAX);
        let (seen, out) = guard_sees(&pool, Location::GpuOnly, req(MIB, 0b010), true, true);
        assert!(seen.is_empty());
        assert!(out
            .expect_err("host memory is not device-local")
            .error
            .to_string()
            .contains("no compatible memory type"));
    }

    /// A backend with no device: a block is its size, and nothing is mapped.
    struct MockBackend;

    impl HeapBackend for MockBackend {
        type Block = u64;
        type Err = std::convert::Infallible;
        type DedicatedTo = ();

        fn create_block(
            &mut self,
            _: u32,
            size: u64,
            _: heapr::BlockKind<'_, ()>,
        ) -> std::result::Result<u64, Self::Err> {
            Ok(size)
        }

        fn destroy_block(&mut self, _: u64) {}

        fn mapped_ptr(&self, _: &u64) -> Option<*mut u8> {
            None
        }
    }
}

#[cfg(test)]
mod type_tests;

/// The pool and the guard on a device. GPU tests: run serially, one device at a time, since each
/// reads the process's memory budget.
#[cfg(test)]
mod gpu_tests {
    use std::sync::Arc;

    use heapr_vulkan::memory_type_for;
    use infr_core::backend::{Backend, Buffer, BufferUsage};
    use infr_core::config::Config;
    use infr_core::SizeSpec;
    use rngr::SplitMix64;

    use super::*;
    use crate::{host_mappable, test_config, Backing, VkBuffer, VulkanBackend};

    const MIB: u64 = 1 << 20;

    /// The tests' configuration with the activation cache (`recycle.rs`) at `mb` MiB.
    fn recycling_config(mb: u64) -> Config {
        let mut cfg = test_config();
        cfg.kernels.vulkan.act_recycle_mb = mb;
        cfg
    }

    fn recycling_backend(mb: u64) -> VulkanBackend {
        VulkanBackend::new_with(Arc::new(recycling_config(mb))).expect("VulkanBackend")
    }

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
        let buffer = unsafe { device.create_buffer(&ci, None) }.expect("create_buffer");
        let req = unsafe { device.get_buffer_memory_requirements(buffer) };
        unsafe { device.destroy_buffer(buffer, None) };
        req
    }

    /// Blocks the heap holds, shared, personal and dedicated, by the adapter's live-block counters.
    fn reported_blocks(be: &VulkanBackend) -> usize {
        be.shared.pool.blocks() as usize
    }

    /// A backend whose `kernels.vulkan.vram_limit` leaves its guard `room` bytes above what the
    /// process used before it was built (its own construction takes some of that), or `None`,
    /// saying so, on a device without a live budget, where the guard charges every request its
    /// size.
    fn limited(room: u64) -> Option<VulkanBackend> {
        limited_with(room, test_config())
    }

    /// [`limited`] on `cfg`.
    fn limited_with(room: u64, mut cfg: Config) -> Option<VulkanBackend> {
        let probe = VulkanBackend::new_with(Arc::new(test_config())).expect("VulkanBackend");
        let v = probe.vram();
        drop(probe);
        if !v.live {
            eprintln!("skip: no VK_EXT_memory_budget, so no block is charged whole");
            return None;
        }
        let used = v.total - v.available;
        // The probe resolved this device's own headroom (`memory.guard_headroom_mib`), which the
        // limited backend keeps: sizing the limit with the generic default would leave a device
        // whose row sets less that many bytes more room than the test asks for.
        cfg.kernels.vulkan.vram_limit = Some(SizeSpec::Bytes(used + v.guard_headroom + room));
        Some(VulkanBackend::new_with(Arc::new(cfg)).expect("VulkanBackend under a limit"))
    }

    /// A pooled `Activations` size the guard checks: at least `VRAM_GUARD_MIN_ALLOC`, and small
    /// enough for the first block a type opens ([`MIN_DEVICE_BLOCK`]), so it is sub-allocated
    /// from a fresh backend and not given a block of its own.
    const REQUEST: u64 = VRAM_GUARD_MIN_ALLOC;

    /// Take all but `leave` bytes of `be`'s room with one allocation of its own, and return the
    /// room left as the guard sees it.
    ///
    /// The room is read once it has settled: memory `limited`'s dropped probe freed can still
    /// count for the first readings after `be` opens, and a filler sized on them leaves the
    /// freed amount as room once the release lands. Settled means stable, not released: a release
    /// held off for longer than the settle's readings span still gets through, whatever its size.
    fn fill_to(be: &VulkanBackend, leave: u64) -> (crate::VkBuffer, u64) {
        let room = infr_testkit::settle::settled("the guard's room", || be.alloc_room());
        let filler = room
            .checked_sub(leave)
            .expect("room above what the test leaves");
        assert!(
            filler >= DEDICATED_MIN,
            "the filler ({filler} B of {room} B of room) must be an allocation of its own"
        );
        let buf = be
            .make_alloc(filler as usize, BufferUsage::Activations)
            .expect("filler");
        (buf, be.alloc_room())
    }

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
        let (filler, left) = fill_to(&be, (REQUEST + block) / 2);
        eprintln!(
            "room left {left} B for a pooled {REQUEST} B buffer that opens a {block} B block"
        );
        assert!(
            (REQUEST..block).contains(&left),
            "the room ({left} B) must hold the request and not its block"
        );
        let opens = be.shared.pool.opens();
        let shared_before = be.shared.pool.inspect(|heap| heap.type_stats(ty));
        let fitted = be
            .make_alloc(REQUEST as usize, BufferUsage::Activations)
            .expect("the schedule's block is refused, so the pool opens one the request's size");
        assert_eq!(be.shared.pool.opens(), opens + 1, "one block was opened");
        let shared_now = be.shared.pool.inspect(|heap| heap.type_stats(ty));
        assert_eq!(
            shared_now.personal_blocks, shared_before.personal_blocks,
            "a shared block, not a personal one"
        );
        assert_eq!(
            shared_now.shared_bytes - shared_before.shared_bytes,
            REQUEST,
            "the new shared block is the request's size, not the schedule's {block} B"
        );
        drop(fitted);
        drop(filler);

        // Room for less than the request: the block its size is refused too, and the refusal names
        // that block, not the schedule's. The refusal releases what the pool and the cache hold
        // that nothing uses and tries again when that gave anything back (`make_buf_ex`), so the
        // release is made first, to leave it nothing to free, and the room is read after it.
        be.release_recycled();
        assert_eq!(
            be.shared
                .pool
                .inspect(|heap| heap.types().map(|ty| heap.empty_bytes(ty)).sum::<u64>()),
            0,
            "an empty block is left for the refusal to free"
        );
        let (_filler, left) = fill_to(&be, REQUEST / 2);
        eprintln!("room left {left} B for a pooled {REQUEST} B buffer");
        assert!(
            left < REQUEST,
            "the room ({left} B) must not hold the request"
        );
        let opens = be.shared.pool.opens();
        let refused = be
            .make_alloc(REQUEST as usize, BufferUsage::Activations)
            .err()
            .expect("the guard must refuse a block the budget cannot hold")
            .to_string();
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
        assert!(refused.contains("INFR_VRAM_LIMIT"), "{refused}");
        assert_eq!(be.shared.pool.opens(), opens, "the pool opened a block");
    }

    /// The bytes `be`'s activation cache holds, as its tally says, and as its entries add up.
    fn held(be: &VulkanBackend) -> u64 {
        let tally = be.activations_held();
        let counted = be.shared.act_recycler.lock().unwrap().held_bytes();
        assert_eq!(tally, counted, "the held-bytes tally is the cache's own");
        tally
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

    /// The bytes the heap has allocated: what a held buffer still counts, as a free would have
    /// returned it.
    fn pooled(be: &VulkanBackend) -> u64 {
        be.shared.pool.inspect(|heap| heap.stats().used_bytes)
    }

    fn handle_of(buf: &dyn Buffer) -> vk::Buffer {
        buf.as_any()
            .downcast_ref::<VkBuffer>()
            .expect("a Vulkan buffer")
            .buffer
    }

    fn read(be: &VulkanBackend, buf: &dyn Buffer, n: usize) -> Vec<u8> {
        let mut out = vec![0xCDu8; n];
        be.download(buf, &mut out).expect("download");
        out
    }

    /// The contents of a buffer taken back out of the cache are what a new one's are: `alloc`
    /// zero-fills, `alloc_zeroed_batch` does, and `alloc_uninit` poisons in a debug build, each
    /// after the buffer is chosen, so the dirtied bytes the last forward left are gone.
    #[test]
    #[ignore = "requires a Vulkan-capable GPU"]
    fn a_recycled_buffer_is_filled_like_a_new_one() {
        let be = recycling_backend(64);
        let n = 1 << 16;
        let dirty = |be: &VulkanBackend| {
            let buf = be.make_alloc(n, BufferUsage::Activations).expect("alloc");
            be.fill_buf(&buf, 0xAB).expect("dirty");
            let handle = buf.buffer;
            drop(buf);
            assert!(held(be) > 0, "the dropped buffer is held");
            handle
        };

        let handle = dirty(&be);
        let zeroed = be.alloc(n, BufferUsage::Activations).expect("alloc");
        assert_eq!(handle_of(&*zeroed), handle, "the cache served the request");
        assert_eq!(held(&be), 0);
        assert!(
            read(&be, &*zeroed, n).iter().all(|&b| b == 0),
            "alloc must zero a recycled buffer"
        );
        drop(zeroed);

        let handle = dirty(&be);
        let batch = be
            .alloc_zeroed_batch(&[n], BufferUsage::Activations)
            .expect("batch");
        assert_eq!(handle_of(&*batch[0]), handle, "the cache served the batch");
        assert!(
            read(&be, &*batch[0], n).iter().all(|&b| b == 0),
            "alloc_zeroed_batch must zero a recycled buffer"
        );
        drop(batch);

        #[cfg(debug_assertions)]
        {
            let handle = dirty(&be);
            let poisoned = be.alloc_uninit(n, BufferUsage::Activations).expect("alloc");
            assert_eq!(handle_of(&*poisoned), handle);
            assert!(
                read(&be, &*poisoned, n).iter().all(|&b| b == 0xFF),
                "alloc_uninit must poison a recycled buffer in a debug build"
            );
        }
    }

    /// Dropping, holding and taking back a buffer moves it between live and held and never counts
    /// it as both: the live tally goes down on the drop and up again on the reuse, the peak does
    /// not count the reuse twice, and the tallies that follow the allocator do not move, since the
    /// buffer is allocated throughout. Releasing the cache then frees it through the pool.
    #[test]
    #[ignore = "requires a Vulkan-capable GPU"]
    fn live_tallies_are_exact_across_drop_hold_and_reuse() {
        let be = recycling_backend(64);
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
        drop(a);
        assert_eq!(act_live(&be), live0, "a held buffer is not live");
        assert!(held(&be) > 0);
        assert_eq!(device_used(&be), used_a, "a held buffer is still allocated");
        assert_eq!(pooled(&be), pooled_a);

        let b = be.make_alloc(n, BufferUsage::Activations).expect("reuse");
        assert_eq!(held(&be), 0);
        assert_eq!(
            act_live(&be),
            live0 + n as u64,
            "a reused buffer is live again"
        );
        assert_eq!(
            act_peak(&be),
            peak0.max(live0 + n as u64),
            "the reuse is not charged on top of the first use"
        );
        assert_eq!(device_used(&be), used_a, "and not allocated again");
        assert_eq!(pooled(&be), pooled_a);

        drop(b);
        assert!(held(&be) > 0);
        assert_pool_consistent(&be, "with a buffer held");
        let freed = be.release_recycled();
        assert!(freed > 0);
        assert_eq!(held(&be), 0);
        assert_eq!(device_used(&be), used0, "releasing frees what was held");
        assert_eq!(pooled(&be), pooled0);
        assert_eq!(act_live(&be), live0);
        assert_pool_consistent(&be, "after the release");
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
        // construction could allocate some (it does not since S5, the UMA probe's host import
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
        External(crate::P2pExport),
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
        fn of<'a>(live: impl IntoIterator<Item = &'a Held>) -> Tally {
            let mut t = Tally::default();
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
        fn of(be: &VulkanBackend) -> Start {
            let (blocks, used_bytes) = be
                .shared
                .pool
                .inspect(|heap| (heap.backend().live_total(), heap.stats().used_bytes));
            Start {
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
        const LIVE_CAP: u64 = 4 * DEDICATED_MIN;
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
                let free = !live.is_empty() && (rng.below(100) < 45 || live_bytes > LIVE_CAP);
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
                            let location =
                                [Location::GpuOnly, Location::CpuToGpu, Location::GpuToCpu]
                                    [rng.below(3) as usize];
                            let force_dedicated = rng.below(8) == 0;
                            be.make_buf_ex(
                                size as usize,
                                location,
                                "script",
                                force_dedicated,
                                false,
                            )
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
        // The spill's memory type: the unified-memory overflow type, else any host-mappable type
        // a device-addressed buffer takes, so the path runs on a discrete card too.
        let spill_type = s.uma_overflow_type.or_else(|| {
            let mp = unsafe {
                s.instance
                    .get_physical_device_memory_properties(s.physical_device)
            };
            let ci = vk::BufferCreateInfo::default()
                .size(size as u64)
                .usage(crate::BUFFER_USAGE | vk::BufferUsageFlags::SHADER_DEVICE_ADDRESS)
                .sharing_mode(vk::SharingMode::EXCLUSIVE);
            let buffer = unsafe { s.device.create_buffer(&ci, None) }.expect("create_buffer");
            let bits = unsafe { s.device.get_buffer_memory_requirements(buffer) }.memory_type_bits;
            unsafe { s.device.destroy_buffer(buffer, None) };
            (0..mp.memory_type_count).find(|&t| {
                bits & (1 << t) != 0 && host_mappable(mp.memory_types[t as usize].property_flags)
            })
        });
        let spill = |ty: u32| {
            let ci = vk::BufferCreateInfo::default()
                .size(size as u64)
                .usage(crate::BUFFER_USAGE | vk::BufferUsageFlags::SHADER_DEVICE_ADDRESS)
                .sharing_mode(vk::SharingMode::EXCLUSIVE);
            let buffer = unsafe { s.device.create_buffer(&ci, None) }.expect("create_buffer");
            let req = unsafe { s.device.get_buffer_memory_requirements(buffer) };
            be.alloc_vram_mapped(buffer, size, &req, ty, crate::MappedUse::Spill, true, false)
                .inspect_err(|_| unsafe { s.device.destroy_buffer(buffer, None) })
        };
        type Make<'a> = Box<dyn Fn() -> infr_core::error::Result<VkBuffer> + 'a>;
        // Each case with the memory type it asks for, when the device has one.
        let cases: [(&str, Option<(u32, Make)>); 3] = [
            (
                "a host KV buffer",
                s.host_overflow_type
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
                eprintln!("skip: {name}: this device has no memory type for it");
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
            let buffer = unsafe { s.device.create_buffer(&ci, None) }.expect("create_buffer");
            let reqs = unsafe { s.device.get_buffer_memory_requirements(buffer) };
            (buffer, reqs)
        };
        // What the guard would be asked for a shared request of `size`, from the heap's own plan.
        let planned = |size: u64| {
            let (buffer, reqs) = buffer_of(size);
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
                eprintln!("skip: {name}: no candidate size commits that on this heap now");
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
        let mut props = unsafe {
            s.instance
                .get_physical_device_memory_properties(s.physical_device)
        };
        let ty = memory_type_for(&props, Location::GpuOnly, u32::MAX).expect("a device-local type")
            as usize;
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
        let buffer = unsafe { s.device.create_buffer(&ci, None) }.expect("create_buffer");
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
            eprintln!("skip: no separate device-local host-visible type on this device");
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
            let buffer = unsafe { device.create_buffer(&ci, None) }.expect("create_buffer");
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
    /// bookkeeping (B-GUARD-POOLED): `CYCLES` cycles of `make_alloc` and drop of a `SIZE` buffer
    /// with `LIVE` pooled buffers held, `ROUNDS` times, printing each round's ns per cycle and
    /// their median. A cycle is the whole of it: the activation cache's lookup (off, with a budget
    /// of zero), the buffer's create, memory bind and destroy, and the pool's allocate and free.
    /// A timing, not a check: it asserts that the buffers came from the pool and that no round
    /// opened or destroyed a block, and that the heap plans each cycle into an open block, since a
    /// cycle that opens a block and frees it leaves the count where it was while it pays a
    /// `vkAllocateMemory` and `vkFreeMemory`. Run it in a release build under `gatr perf`, and
    /// alternate the two builds.
    #[test]
    #[ignore = "requires a Vulkan-capable GPU; a timing, run under gatr perf"]
    fn pooled_allocate_and_free_cycle_time() {
        const SIZE: usize = 256 << 10;
        const LIVE: usize = 300;
        const CYCLES: usize = 2000;
        const ROUNDS: usize = 7;
        let be = recycling_backend(0);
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

    /// A budget of zero holds nothing: the drop frees the buffer as it did before the cache.
    #[test]
    #[ignore = "requires a Vulkan-capable GPU"]
    fn a_budget_of_zero_frees_a_dropped_buffer() {
        let be = recycling_backend(0);
        let used0 = device_used(&be);
        let buf = be
            .make_alloc(1 << 14, BufferUsage::Activations)
            .expect("alloc");
        assert!(device_used(&be) > used0);
        drop(buf);
        assert_eq!(held(&be), 0);
        assert_eq!(device_used(&be), used0, "freed, not held");
    }

    /// The tests' configuration with the activation cache at `recycle_mb` MiB and
    /// `memory.retain_mib` at `retain_mib`.
    fn retaining_config(recycle_mb: u64, retain_mib: u32) -> Config {
        let mut cfg = recycling_config(recycle_mb);
        cfg.kernels
            .vulkan
            .tune
            .pin("memory.retain_mib", &retain_mib.to_string());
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

    /// The room the guard itself sees right now, without the held bytes `alloc_room` adds to it:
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
    /// opens, a cache it gives back), since that reading leaves the window on a code path that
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
        /// leaves the cache and the kept blocks as they were: one that leaves the settled room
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
        ///   refusal gives the held buffers back and trims the kept blocks before it retries,
        ///   which destroys what the step is about. So the guard refusing a filler, or a filler
        ///   or its drop changing the held bytes or the empty device-local bytes.
        fn place(
            be: &'a VulkanBackend,
            window: std::ops::Range<u64>,
            step: &str,
        ) -> Option<(crate::VkBuffer, Room<'a>)> {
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
                    // for it, and a refusal drains the cache: the room moved down since the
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
                    let (cache, kept) = (held(be), be.shared.pool.empty_bytes());
                    let Ok(buf) = be.make_alloc(filler as usize, BufferUsage::Activations) else {
                        break 'tries "the guard refused the filler".to_string();
                    };
                    let right_after = room_now(be);
                    let after = guard_room(be);
                    if (held(be), be.shared.pool.empty_bytes()) != (cache, kept) {
                        break 'tries "the filler took the cache's or the kept blocks' memory"
                            .to_string();
                    }
                    if !window.contains(&after) {
                        missed.push((predicted, right_after, after));
                        drop(buf);
                        if (held(be), be.shared.pool.empty_bytes()) != (cache, kept) {
                            break 'tries "dropping a filler changed the cache or the kept blocks"
                                .to_string();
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
            eprintln!(
                "skip: {step}: {why}, for {window:?}, readings before the filler {before:?}, \
                 (predicted leftover, room right after, room settled after) of each filler \
                 {missed:?}"
            );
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
            eprintln!(
                "skip: {step}: the room left {:?} (a margin of {} B either side of its middle), \
                 readings {:?}",
                self.window,
                (self.window.end - self.window.start) / 2,
                self.seen
            );
        }
    }

    /// The guard counts the blocks the held buffers keep open. With room for a request but not for
    /// the block the schedule would open, the pool opens a block the request's size and the cache
    /// is left alone; only when the room cannot hold even that block does the refusal give the held
    /// buffers back, destroy the blocks they emptied (`Pool::trim`), and try again, which then
    /// fits.
    ///
    /// The same with no cache and the blocks kept empty by `memory.retain_mib`: the refusal trims
    /// the kept blocks, whose bytes the guard counted as used, and the retry fits. Only this case
    /// depends on `Pool::trim`: leave it out of `VulkanShared::release_recycled` and the second
    /// step here is refused outright, while draining the cache empties blocks that the policy
    /// destroys unless they are a type's last.
    #[test]
    #[ignore = "requires a Vulkan-capable GPU"]
    fn a_guard_refusal_drains_the_cache_and_then_succeeds() {
        the_refusal_gives_the_cache_back();
        the_refusal_trims_the_kept_blocks();
    }

    /// The first half of [`a_guard_refusal_drains_the_cache_and_then_succeeds`]: the activation
    /// cache. Each step places its own room ([`Room`]) and is skipped, with the readings printed,
    /// only where that room left the window it is about; a skipped step leaves the next one to
    /// run on what it left.
    fn the_refusal_gives_the_cache_back() {
        let Some(be) = limited_with(4 * MAX_DEVICE_BLOCK, recycling_config(64)) else {
            return;
        };
        // Fill the open blocks until the next request would open one of a block's worth the
        // room cannot hold, then drop everything into the cache.
        let (live, block) = fill_blocks(&be);
        drop(live);
        let cached = held(&be);
        assert!(cached > 0, "the buffers are held");

        // The cache is what the step below gives back, and a refusal that drains it cannot be
        // undone: a step above that lost it leaves the step below nothing to test.
        if !the_request_block_fits_and_the_cache_stays(&be, block, cached) {
            eprintln!("skip: the cache was given back before the next step placed its room");
            return;
        }
        the_cache_is_given_back_when_not_even_the_request_block_fits(&be);
    }

    /// Room for the request and not for its block: the pool opens a block the request's size and
    /// the cache (`cached` bytes) is left alone. Whether the cache is still held on return, on
    /// every path: a step skipped before it allocates leaves it as it found it, and one where a
    /// refusal gave it back (the filler's, which [`Room::place`] detects, or the request's own)
    /// reports that.
    ///
    /// The asserts that read no room are the heap's plan and the guard's bookkeeping, which the
    /// room does not move: the open blocks are the ones the cache left, since the filler is a
    /// block of its own, and the guard is only asked, never allocated against.
    fn the_request_block_fits_and_the_cache_stays(
        be: &VulkanBackend,
        block: u64,
        cached: u64,
    ) -> bool {
        // A size no held buffer has, so the request reaches the allocator, and no open block has
        // room for it: the guard is asked about a new block.
        let size = REQUEST as usize + 4096;
        let own = requirements_of(be, size).size;
        let step = "room for the request and not for its block";
        let Some((_filler, mut room)) = Room::place(be, own..block, step) else {
            return held(be) == cached;
        };
        let blocks = reported_blocks(be);
        let want = commit_of(be, size, BufferUsage::Activations);
        assert!(matches!(want, Commit::NewBlock { .. }), "{want:?}");
        room.read();
        let refused = be.check_vram_commit(want).is_err();
        room.read();
        if !room.ensure(
            refused,
            &format!("without the cache's memory the guard refuses {want:?}"),
        ) {
            return held(be) == cached;
        }
        assert_eq!(
            reported_blocks(be),
            blocks,
            "asking the guard opened nothing"
        );

        // The block the request's size fits the room: no drain.
        let opens = be.shared.pool.opens();
        let Ok(_buf) = be.make_alloc(size, BufferUsage::Activations) else {
            room.failed("the pool opens a block the request's size, which fits");
            return held(be) == cached;
        };
        if !room.ensure(
            be.shared.pool.opens() == opens + 1,
            "the pool opened one block, the request's size",
        ) {
            return held(be) == cached;
        }
        let intact = held(be) == cached;
        room.ensure(intact, "the cache was not drained");
        intact
    }

    /// Room for less than the request: even its own block is refused, so the refusal gives the
    /// held buffers back and the retry fits.
    ///
    /// Runs only with the cache the step above started from still held, so the asserts that read
    /// no room (the request opens a block, the guard's question opens none, the pool's books
    /// agree) hold on correct code whatever the room does.
    fn the_cache_is_given_back_when_not_even_the_request_block_fits(be: &VulkanBackend) {
        // A new size, so a buffer dropped into the cache does not serve it.
        let size = REQUEST as usize + 8192;
        let own = requirements_of(be, size).size;
        let step = "room for less than the request";
        let Some((_filler, mut room)) = Room::place(be, 0..own, step) else {
            return;
        };
        let want = commit_of(be, size, BufferUsage::Activations);
        assert!(matches!(want, Commit::NewBlock { .. }), "{want:?}");
        let blocks = reported_blocks(be);
        room.read();
        let refused = be
            .check_vram_commit(Commit::NewBlock {
                block: own,
                request: own,
            })
            .is_err();
        room.read();
        if !room.ensure(
            refused,
            "without the cache's memory not even a block the request's size fits",
        ) {
            return;
        }
        assert_eq!(
            reported_blocks(be),
            blocks,
            "asking the guard opened nothing"
        );
        let Ok(buf) = be.make_alloc(size, BufferUsage::Activations) else {
            room.failed("the refusal gives the held buffers back and the retry fits");
            return;
        };
        if !room.ensure(held(be) == 0, "the cache was given back")
            || !room.ensure(
                reported_blocks(be) < blocks,
                "the blocks the cache emptied were destroyed, the last one included",
            )
        {
            return;
        }
        assert_pool_consistent(be, "after the guard drained the cache");
        drop(buf);
    }

    /// The second half of [`a_guard_refusal_drains_the_cache_and_then_succeeds`]: the blocks
    /// `memory.retain_mib` keeps, held to the same terms as the first.
    fn the_refusal_trims_the_kept_blocks() {
        let Some(be) = limited_with(4 * MAX_DEVICE_BLOCK, retaining_config(0, 1024)) else {
            return;
        };
        let ty = device_type_of(&be, REQUEST as usize);
        let (live, block) = fill_blocks(&be);
        assert_eq!(
            block, DEDICATED_MIN,
            "the first block past the pooled sizes"
        );
        drop(live);
        assert_eq!(held(&be), 0, "no cache");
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
            eprintln!("skip: the kept blocks were trimmed before the next step placed its room");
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

    /// Open shared blocks with pooled `GpuOnly` buffers that are not activations (so no cache
    /// holds them), the last one of at least [`DEDICATED_MIN`], and free them again, so the
    /// blocks `memory.retain_mib` keeps are left empty. Returns the device-local empty bytes then.
    fn keep_empty_blocks(be: &VulkanBackend) -> u64 {
        let (mut live, _) = fill_blocks_unheld(be);
        live.push(opening_buffer(be));
        drop(live);
        let empty = be.shared.pool.empty_bytes();
        assert!(empty > 0, "the emptied blocks are kept");
        empty
    }

    /// A pooled `GpuOnly` buffer just below [`DEDICATED_MIN`], which no block [`fill_blocks`]
    /// leaves open has room for, so it opens a block of its own size or more; no cache holds it.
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

    /// [`fill_blocks`] with buffers no cache holds: `make_buf_ex` without `make_alloc`'s
    /// activation tally.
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

    /// A reading of the free memory counts what the backend holds that nothing uses as available
    /// (the held activation buffers and, with a live budget, the empty device-local blocks the
    /// pool keeps), as an estimate of the room they give, and drains nothing: the cache holds
    /// the same buffers after it and the pool the same empty blocks. To see it fail, have
    /// `VulkanBackend::vram` read `act_held` alone.
    #[test]
    #[ignore = "requires a Vulkan-capable GPU"]
    fn a_reading_of_room_adds_the_held_bytes_and_drains_nothing() {
        let be = VulkanBackend::new_with(Arc::new(retaining_config(64, 1024))).expect("backend");
        let empty = keep_empty_blocks(&be);
        let buf = be
            .make_alloc(1 << 20, BufferUsage::Activations)
            .expect("alloc");
        drop(buf);
        let held_bytes = held(&be);
        assert!(held_bytes > 0, "the buffer is held");
        // The buffer may have landed in a kept block: the empty bytes are read again.
        let reclaimable = if be.shared.has_mem_budget {
            held_bytes + be.shared.pool.empty_bytes()
        } else {
            held_bytes
        };
        assert!(
            !be.shared.has_mem_budget || reclaimable > held_bytes,
            "the kept blocks ({empty} B before the buffer) count with a live budget"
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
            "vram() is the guard's available ({}) plus the held {reclaimable} B, up to the total; \
             got {}",
            last.0, last.1
        );
        let kept = be.shared.pool.empty_bytes();
        assert_eq!(held(&be), held_bytes, "a reading drained the cache");
        let _ = be.alloc_room();
        assert_eq!(held(&be), held_bytes, "alloc_room drained the cache");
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
    /// wait for the driver's reading out of `VulkanShared::release_recycled` (on RADV the KV
    /// buffer is then refused by the guard's stale figure and goes to system RAM).
    #[test]
    #[ignore = "requires a Vulkan-capable GPU"]
    fn a_kv_buffer_takes_vram_kept_by_empty_blocks() {
        let Some(be) = limited_with(4 * MAX_DEVICE_BLOCK, retaining_config(0, 1024)) else {
            return;
        };
        if !be.spill_armed() {
            eprintln!("skip: kv.overflow's placement is not armed on this device (unified memory)");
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
        let (_filler, _) = fill_to(&be, LEAVE);
        let room = guard_room(&be);
        let bytes = (room + empty / 2) / 2;
        let committed = be.shared.kv_alloc_cost().0.committed(bytes);
        assert!(
            2 * committed > room && 2 * committed + 4 * MIB < room + empty,
            "a {bytes} B buffer (committing {committed} B) needs the {empty} B kept with {room} B \
             of room"
        );
        let before = be.kv_spill_counts();
        let kv = be
            .alloc(bytes as usize, BufferUsage::KvCache)
            .expect("the KV buffer");
        let after = be.kv_spill_counts();
        assert_eq!(
            (
                after.vram_bufs - before.vram_bufs,
                after.host_bufs - before.host_bufs
            ),
            (1, 0),
            "the buffer stays in device memory"
        );
        assert_eq!(
            be.shared.pool.empty_bytes(),
            0,
            "the kept blocks were trimmed"
        );
        assert_pool_consistent(&be, "after the KV placement trimmed the kept blocks");
        drop(kv);
    }

    /// On unified memory, the spill to the other heap counts the empty blocks the pool keeps
    /// (`memory.retain_mib`) as device-local room: a buffer that fits the device-local heap only
    /// once they are destroyed has them trimmed and stays there, where without them it would be
    /// spilled. To see it fail, have `make_buf_ex_once`'s spill check add `act_held` alone.
    #[test]
    #[ignore = "requires a Vulkan-capable GPU"]
    fn a_uma_buffer_takes_device_local_room_kept_by_empty_blocks() {
        let be = VulkanBackend::new_with(Arc::new(retaining_config(0, 1024))).expect("backend");
        if be.shared.uma_overflow_type.is_none() {
            eprintln!("skip: not a unified-memory device with an overflow heap");
            return;
        }
        if !be.shared.has_mem_budget {
            eprintln!("skip: no VK_EXT_memory_budget, so empty blocks are not reclaimable room");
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

    /// `Pool::trim` destroys every empty shared block and touches nothing live: the bytes it
    /// returns are the empty blocks' of every type, the device-local ones `Pool::empty_bytes`
    /// counted among them; the block count drops by the blocks destroyed and the opens count
    /// does not move; and the `prof.vram` record of live allocations and the heap's own books are
    /// what they were, so the buffers still live are freed exactly. To see it fail, have
    /// `Pool::trim` clear the live record, or return 0.
    #[test]
    #[ignore = "requires a Vulkan-capable GPU"]
    fn a_trim_frees_the_empty_blocks_and_keeps_the_pool_tally_exact() {
        let mut cfg = retaining_config(0, 1024);
        cfg.prof.vram = true;
        let be = VulkanBackend::new_with(Arc::new(cfg)).expect("VulkanBackend");
        let pool = &be.shared.pool;
        // Keep one buffer live in each block, so some blocks survive the trim, and empty the
        // rest of them.
        let (mut live, _) = fill_blocks_unheld(&be);
        let mut kept = Vec::new();
        let mut seen = std::collections::HashSet::new();
        for buf in live.drain(..) {
            if let Backing::Pooled(alloc, _) = &buf.backing {
                if seen.insert(vk::Handle::as_raw(pool.memory(alloc))) {
                    kept.push(buf);
                }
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
}

#[cfg(test)]
mod differential_tests;
