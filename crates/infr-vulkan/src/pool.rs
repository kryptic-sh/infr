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
//!   last one to empty, whatever its size. [`Pool::release`] destroys every empty block, the kept
//!   ones included.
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
    AllocationSizes, DedicatedBuffer, Location, MemoryTypeSel, VkBackend, VkErr, VkPolicy, allocate,
};
use infr_core::error::{Error, Result, backend as be};

use crate::{DEDICATED_MIN, VRAM_GUARD_MIN_ALLOC, reported_types};

/// The first shared block of a memory type that is not host-visible. The budget counts an open
/// block whole and the policy keeps a type's last block for the whole session, so a small heap
/// (2 GiB on a laptop GPU) must not lose a fixed 256 MiB to the few MiB of small buffers a model
/// keeps in it. It is the smallest block gpu-allocator would open.
pub const MIN_DEVICE_BLOCK: u64 = 4 << 20;

/// The most a shared block of a device-local memory type grows to: the fixed size gpu-allocator
/// used before block sizes were requestable, so a type that fills keeps the large blocks that
/// waste the fewest `VkDeviceMemory` objects.
pub const MAX_DEVICE_BLOCK: u64 = 256 << 20;

/// The first shared block of a host-visible memory type, for the same reason as
/// [`MIN_DEVICE_BLOCK`].
pub const MIN_HOST_BLOCK: u64 = 4 << 20;

/// The most a shared block of a host-visible memory type grows to: gpu-allocator's former fixed
/// size for one.
pub const MAX_HOST_BLOCK: u64 = 64 << 20;

/// The block sizes the pool opens at the default `memory.block_min_mib` and
/// `memory.block_max_mib`, which `heapr_vulkan`'s own default also is.
pub fn allocation_sizes() -> AllocationSizes {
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
pub fn block_policy(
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
pub struct BlockSizing {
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
        Self {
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
        Self {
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
pub struct BlockPolicy {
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
        Self {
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
    reported_types(props)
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

/// What [`release_from`] destroyed.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Released {
    /// The bytes of the empty blocks [`Heap::trim`] destroyed.
    pub trimmed: u64,
    /// By how much the blocks of the counted memory types shrank, the frees' blocks included.
    pub destroyed: u64,
}

/// Every block of the memory types `counted` accepts, in bytes.
fn block_bytes_of<A: heapr::HeapBackend, P: Policy>(
    heap: &Heap<A, P>,
    counted: impl Fn(usize) -> bool,
) -> u64 {
    heap.types()
        .filter(|&ty| counted(ty as usize))
        .map(|ty| {
            let t = heap.type_stats(ty);
            t.shared_bytes + t.personal_bytes + t.dedicated_bytes
        })
        .sum()
}

/// Free `allocs`, then destroy every empty block, and say what that destroyed. Holding the heap
/// exclusively throughout, so another thread's allocation cannot move the figure.
fn release_from<A: heapr::HeapBackend, P: Policy>(
    heap: &mut Heap<A, P>,
    allocs: impl IntoIterator<Item = Allocation>,
    counted: impl Fn(usize) -> bool,
) -> Released {
    let before = block_bytes_of(heap, &counted);
    for alloc in allocs {
        heap.free(alloc);
    }
    let trimmed = heap.trim();
    Released {
        trimmed,
        destroyed: before.saturating_sub(block_bytes_of(heap, &counted)),
    }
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
pub enum Commit {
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
            Self::Own(bytes) => bytes,
            Self::InOpenBlock => 0,
            Self::NewBlock { block, .. } => block,
        }
    }

    /// The bytes the guard checks against the budget, or `None` when it lets this through
    /// unasked: below [`VRAM_GUARD_MIN_ALLOC`], so a sub-allocation inside an open block never
    /// costs a driver query, while one that opens a block is checked whatever its own size, except
    /// the block of exactly the request's size that follows a refused schedule block
    /// ([`allocate_fitted`]), which is let through when it is below the minimum
    /// (docs/backlog/pool-fit-request-untracked.md).
    pub(crate) fn checked(self) -> Option<u64> {
        let bytes = self.bytes();
        (bytes >= VRAM_GUARD_MIN_ALLOC).then_some(bytes)
    }
}

/// The guard's decision: whether an allocation committing `commit` is admitted, `reading` giving
/// the budget's (used, budget) bytes. A commitment the guard lets through unasked
/// ([`Commit::checked`]) is admitted without a reading, so it costs no driver query.
pub fn admits(commit: Commit, reading: impl FnOnce() -> (u64, u64)) -> bool {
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
pub fn fits_budget(used: u64, want: u64, budget: u64) -> bool {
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
pub enum PoolUse {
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
pub fn dedicates(pool_use: PoolUse, size: u64, tuning: &crate::tuning::Tuning) -> bool {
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
        Self(Arc::clone(flag))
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
pub struct Failed {
    pub(crate) error: Error,
    retry: bool,
}

impl From<Error> for Failed {
    /// An error that freeing memory may cure: the guard's refusal, the driver's out of memory.
    fn from(error: Error) -> Self {
        Self { error, retry: true }
    }
}

impl From<HeapErr<VkErr, Error>> for Failed {
    fn from(e: HeapErr<VkErr, Error>) -> Self {
        match e {
            HeapErr::Refused(error) => error.into(),
            // The request is bigger than the heap its memory type is in: freeing memory cannot
            // make the heap bigger, so nothing a retry does differs from the first attempt.
            HeapErr::Backend(VkErr::HeapTooSmall) => Self {
                error: be(format!("heapr_vulkan::allocate: {}", VkErr::HeapTooSmall)),
                retry: false,
            },
            other => be(format!("heapr_vulkan::allocate: {other}")).into(),
        }
    }
}

/// `once`, and once more if it failed in a way a retry can cure and `release` gave memory back
/// (`release` returns the bytes it freed).
pub fn try_after_release<T>(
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
pub enum MemKind {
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
        !matches!(self, Self::Sub(_))
    }
}

/// Bytes in one memory type, of one kind: a single live allocation in [`Pool`]'s record of them,
/// or the sum of every allocation of that type and kind in a [`Breakdown`].
pub type Live = (usize, MemKind, u64);

/// The live memory a `prof.vram` checkpoint breaks down, read at one instant.
pub struct Breakdown {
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
pub struct Pool {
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
        let types: Vec<vk::MemoryPropertyFlags> = reported_types(&props)
            .iter()
            .map(|t| t.property_flags)
            .collect();
        // SAFETY: the caller's contract is `VkBackend::new`'s, with the device-address feature
        // enabled (`VulkanShared::new` requires it of the device).
        let backend = unsafe { VkBackend::new(device, props, true) };
        Self {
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
    #[cfg(test)]
    pub(crate) fn allocate(
        &self,
        requirements: vk::MemoryRequirements,
        location: Location,
        dedicated: Option<DedicatedBuffer>,
        live: bool,
        admit: impl FnMut(Commit) -> Result<()>,
    ) -> std::result::Result<Allocation, Failed> {
        self.allocate_with(
            requirements,
            location,
            dedicated,
            live,
            admit,
            |heap, reqs, dedicated, admit| allocate(heap, location, reqs, dedicated, admit),
        )
    }

    /// Allocate `requirements` in the pinned `(primary, fallback)` memory types chosen by
    /// [`crate::MemoryPlan`], retrying once in `fallback` if `primary` fails with a backend error
    /// (such as [`VkErr::HeapTooSmall`] on a small BAR window). `location` is only for the
    /// `prof.vram` breakdown's [`MemKind`].
    pub(crate) fn allocate_pinned(
        &self,
        requirements: vk::MemoryRequirements,
        types: (u32, Option<u32>),
        location: Location,
        dedicated: Option<DedicatedBuffer>,
        live: bool,
        admit: impl FnMut(Commit) -> Result<()>,
    ) -> std::result::Result<Allocation, Failed> {
        let (primary, fallback) = types;
        self.allocate_with(
            requirements,
            location,
            dedicated,
            live,
            admit,
            |heap, reqs, dedicated, admit| {
                let first = allocate(
                    heap,
                    MemoryTypeSel::Explicit(primary),
                    reqs,
                    dedicated,
                    &mut *admit,
                );
                match (first, fallback) {
                    (Err(HeapErr::Backend(_)), Some(fb)) => {
                        allocate(heap, MemoryTypeSel::Explicit(fb), reqs, dedicated, admit)
                    }
                    (outcome, _) => outcome,
                }
            },
        )
    }

    /// Shared body of [`Pool::allocate`] and [`Pool::allocate_pinned`].
    fn allocate_with(
        &self,
        requirements: vk::MemoryRequirements,
        location: Location,
        dedicated: Option<DedicatedBuffer>,
        live: bool,
        mut admit: impl FnMut(Commit) -> Result<()>,
        mut place: impl FnMut(
            &mut Heap<VkBackend, BlockPolicy>,
            vk::MemoryRequirements,
            Option<DedicatedBuffer>,
            &mut dyn FnMut(&heapr::Commit) -> Result<()>,
        )
            -> std::result::Result<heapr_vulkan::Placed, HeapErr<VkErr, Error>>,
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
                |heap, admit| place(heap, requirements, dedicated, admit),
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
        self.untrack(&mut inner, &alloc);
        inner.heap.free(alloc);
    }

    /// Drop `alloc` from the record of live allocations, ahead of freeing it.
    fn untrack(&self, inner: &mut PoolInner, alloc: &Allocation) {
        if self.track {
            let memory = vk::Handle::as_raw(inner.heap.block(alloc).memory());
            inner.live.remove(&(memory, alloc.offset()));
        }
    }

    /// The `VkDeviceMemory` `alloc` lives in, to bind its buffer to at [`Allocation::offset`].
    pub(crate) fn memory(&self, alloc: &Allocation) -> vk::DeviceMemory {
        self.lock().heap.block(alloc).memory()
    }

    /// Total byte size of the `VkDeviceMemory` block backing `alloc`.
    pub(crate) fn block_size(&self, alloc: &Allocation) -> u64 {
        self.lock().heap.block(alloc).size()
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

    /// Destroy every empty shared block of every memory type ([`Heap::trim`]): each type's last
    /// block and the ones `memory.retain_mib` kept. Returns their bytes. A trimmed block holds no
    /// live allocation, so the breakdown's record ([`PoolInner::live`]) has nothing in it to drop,
    /// and [`Pool::blocks`] reads the adapter's counters, which the destroy itself moves. The
    /// opens count ([`Pool::opens`]) counts blocks made, so a trim leaves it as it is.
    #[cfg(test)]
    pub(crate) fn trim(&self) -> u64 {
        self.lock().heap.trim()
    }

    /// [`release_from`] on this pool's heap, under one hold of its lock.
    pub(crate) fn release(
        &self,
        allocs: Vec<Allocation>,
        counted: impl Fn(usize) -> bool,
    ) -> Released {
        let mut inner = self.lock();
        for alloc in &allocs {
            self.untrack(&mut inner, alloc);
        }
        release_from(&mut inner.heap, allocs, counted)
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
#[path = "pool/pool_tests.rs"]
mod tests;

#[cfg(test)]
mod type_tests;

/// The pool and the guard on a device. GPU tests: run serially, one device at a time, since each
/// reads the process's memory budget.
#[cfg(test)]
#[path = "pool/gpu_tests.rs"]
mod gpu_tests;
