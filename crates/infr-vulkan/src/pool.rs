//! What a device-local allocation commits, for the VRAM guard (`VulkanBackend::check_vram_commit`).
//!
//! gpu-allocator sub-allocates a buffer below `DEDICATED_MIN` from a shared block of its own, and a
//! device's live memory budget counts each such block whole from the moment it is opened (on a
//! driver whose own figure does not, the backend holds the reading at the budget it had at open,
//! which makes it so: `VulkanShared::budget_ceiling`). A pooled buffer that lands in the free space
//! of an open block therefore commits nothing new, and one that opens a block commits the whole
//! block, whatever its own size. gpu-allocator can say which of the two a request will do only by
//! walking every allocation it holds (`generate_report`), so
//! [`PoolLedger`] keeps its own copy of the shared blocks, updated where the backend allocates and
//! frees, and answers from that.
//!
//! The copy follows gpu-allocator 0.28's rules, read in its source:
//!
//! - `Allocator::new` keeps the `AllocationSizes` it is created with ([`allocation_sizes`]). The
//!   shared block a memory type opens is `AllocationSizes::get_memblock_size`: the type's minimum
//!   block size doubled once per shared block the type already has open (at most seven times),
//!   capped at its maximum ([`memblock_size`]). The minimums are [`MIN_DEVICE_BLOCK`] and
//!   [`MIN_HOST_BLOCK`], the maximums [`MAX_DEVICE_BLOCK`] and [`MAX_HOST_BLOCK`]; a type is
//!   host-visible or not by its flags.
//! - A request goes to the first memory type its buffer accepts that has the flags its location
//!   prefers, else the first with the flags it requires (`Allocator::allocate`,
//!   `find_memorytype_index`): device-local for `GpuOnly`; host-visible, coherent and device-local,
//!   else host-visible and coherent, for `CpuToGpu`; host-visible, coherent and cached, else
//!   host-visible and coherent, for `GpuToCpu`. (A `CpuToGpu` request that fails in its preferred
//!   type is retried in the required one; only that failure path is not foreseen.)
//! - Within that type a request takes a free range of any open shared block, and a new block is
//!   opened only when none has room (`MemoryType::allocate`). A free range has room when the
//!   request, placed at its alignment, ends inside it (`FreeListAllocator::allocate`); every
//!   allocation this backend makes is linear, so the buffer-image granularity never moves one.
//! - An allocation's chunk starts where the free range it was carved from started, so the padding
//!   its alignment needed is part of it; adjacent free ranges merge when one is freed.
//! - An emptied shared block is destroyed unless it is the last one open in its type
//!   (`MemoryType::free`): whichever block empties while it is the only one left stays, whatever
//!   its size, so the block kept is the last one to empty and not the first one opened. The type's
//!   open count falls with each destroyed block, and so does the size of the next block.
//! - A request larger than the block its type would open next (`get_memblock_size` at the type's
//!   open block count now, so a small first block makes a mid-sized request one of these) gets a
//!   block of its own, as a dedicated one does; the ledger leaves both out. Such a block is
//!   destroyed when its allocation is freed and is not one of the type's open shared blocks.
//!
//! [`Pool`] puts gpu-allocator and the ledger behind one lock and is the only way to reach
//! gpu-allocator, so no allocation or free can miss the ledger, and the guard's check of what an
//! allocation commits and the allocation itself cannot be split by another thread's.
//!
//! With `prof.vram` on, [`Pool`] also keeps every live allocation's memory type and kind, the
//! memory the backend allocates itself included ([`Pool::raw_allocated`]), for the checkpoints'
//! breakdown by memory type ([`Pool::breakdown`]).
//!
//! `ledger_matches_gpu_allocators_blocks` and `predicted_commits_are_what_gpu_allocator_opens`
//! hold the copy against gpu-allocator's own report on a device, so a gpu-allocator release that
//! changes any of this fails there; `the_mirror_is_of_the_resolved_gpu_allocator` fails without a
//! GPU when the resolved version is not the one these rules were read in.

use std::collections::{BTreeMap, BTreeSet, HashMap};
use std::sync::Mutex;

use ash::vk;
use gpu_allocator::vulkan::{Allocation, AllocationCreateDesc, AllocationScheme, Allocator};
use gpu_allocator::AllocationSizes;
use heapr_vulkan::Location;
use infr_core::error::{backend as be, Result};

use crate::{DEDICATED_MIN, VRAM_GUARD_MIN_ALLOC};

/// The gpu-allocator release whose source the module documentation's rules were read in.
pub(crate) const MIRRORED_GPU_ALLOCATOR: &str = "0.28.0";

/// The first shared block of a memory type that is not host-visible. The budget counts an open
/// block whole and gpu-allocator keeps a type's last block for the whole session, so a small
/// heap (2 GiB on a laptop GPU) must not lose a fixed 256 MiB to the few MiB of small buffers a
/// model keeps in it. It is gpu-allocator's own floor for a block size (it clamps lower values up
/// to it), the smallest block it will open.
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

/// The gpu-allocator location a [`Location`] is asked of it as. The one place its own location type
/// is named.
fn ga_location(location: Location) -> gpu_allocator::MemoryLocation {
    use gpu_allocator::MemoryLocation as G;
    match location {
        Location::GpuOnly => G::GpuOnly,
        Location::CpuToGpu => G::CpuToGpu,
        Location::GpuToCpu => G::GpuToCpu,
    }
}

/// The block sizes the backend builds gpu-allocator with.
pub(crate) fn allocation_sizes() -> AllocationSizes {
    AllocationSizes::new(MIN_DEVICE_BLOCK, MIN_HOST_BLOCK)
        .with_max_device_memblock_size(MAX_DEVICE_BLOCK)
        .with_max_host_memblock_size(MAX_HOST_BLOCK)
}

/// The shared block a memory type with `open` shared blocks open already would open next:
/// `AllocationSizes::get_memblock_size` for [`allocation_sizes`]. Doubles from the minimum with
/// each open block, and the doubling stops at the seventh as gpu-allocator's does.
pub(crate) fn memblock_size(host: bool, open: usize) -> u64 {
    let (min, max) = if host {
        (MIN_HOST_BLOCK, MAX_HOST_BLOCK)
    } else {
        (MIN_DEVICE_BLOCK, MAX_DEVICE_BLOCK)
    };
    (min << open.min(7)).min(max)
}

/// What admitting a device-local allocation commits on a device whose live budget counts
/// gpu-allocator's blocks whole.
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
    /// costs a driver query, while one that opens a block is checked whatever its own size.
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

/// One open shared block.
struct Block {
    ty: usize,
    size: u64,
    /// Every live chunk, start to end; the gaps between them are the block's free ranges.
    chunks: BTreeMap<u64, u64>,
}

/// A copy of gpu-allocator's shared blocks: their chunks and free ranges, by memory type. See the
/// module documentation for the rules it follows.
pub(crate) struct PoolLedger {
    /// Each memory type's property flags, by index.
    types: Vec<vk::MemoryPropertyFlags>,
    /// Open shared blocks by their `VkDeviceMemory` handle.
    blocks: BTreeMap<u64, Block>,
    /// Every free range of every open block, as (memory type, length, start, block), so the ranges
    /// long enough for a request are one range query away.
    free: BTreeSet<(usize, u64, u64, u64)>,
    /// Open shared blocks per memory type: gpu-allocator's `active_general_blocks`.
    open: Vec<usize>,
    /// The pooled allocations that got a block of their own (larger than the shared block their
    /// type would open), by `VkDeviceMemory` handle, with the block's size: left out of
    /// [`PoolLedger::blocks`], kept for the tests that hold the ledger against gpu-allocator's
    /// report.
    #[cfg(test)]
    personal: BTreeMap<u64, u64>,
    /// Set once an update found the copy disagreeing with what gpu-allocator did. From then on
    /// every pooled request is charged a whole block, which never admits more than the device
    /// commits.
    lost: bool,
}

impl PoolLedger {
    pub(crate) fn new(types: Vec<vk::MemoryPropertyFlags>) -> Self {
        let open = vec![0; types.len()];
        PoolLedger {
            types,
            blocks: BTreeMap::new(),
            free: BTreeSet::new(),
            open,
            #[cfg(test)]
            personal: BTreeMap::new(),
            lost: false,
        }
    }

    /// The memory type gpu-allocator gives a request at `location` whose buffer accepts
    /// `type_bits`: the first accepted type with the flags the location prefers, else the first
    /// with the flags it requires.
    pub(crate) fn type_for(&self, location: Location, type_bits: u32) -> Option<usize> {
        use vk::MemoryPropertyFlags as F;
        let host = F::HOST_VISIBLE | F::HOST_COHERENT;
        let (preferred, required) = match location {
            Location::GpuOnly => (F::DEVICE_LOCAL, F::DEVICE_LOCAL),
            Location::CpuToGpu => (host | F::DEVICE_LOCAL, host),
            Location::GpuToCpu => (host | F::HOST_CACHED, host),
        };
        let first = |flags: F| {
            (0..self.types.len())
                .find(|&i| type_bits & (1 << i) != 0 && self.types[i].contains(flags))
        };
        first(preferred).or_else(|| first(required))
    }

    /// The memory type an allocation with `props` was placed in: gpu-allocator takes the first
    /// accepted type holding the flags it searched for, so no earlier accepted type has exactly
    /// these.
    fn type_of(&self, props: vk::MemoryPropertyFlags, type_bits: u32) -> Option<usize> {
        (0..self.types.len()).find(|&i| type_bits & (1 << i) != 0 && self.types[i] == props)
    }

    /// The shared block memory type `ty` opens next: also the size a request must not exceed to be
    /// sub-allocated rather than given a block of its own.
    fn block_size(&self, ty: usize) -> u64 {
        memblock_size(
            self.types[ty].contains(vk::MemoryPropertyFlags::HOST_VISIBLE),
            self.open[ty],
        )
    }

    /// What an allocation with `req` at `location` commits. `own` is an allocation that gets
    /// memory of its own (a dedicated scheme, or the unified-memory spill); a request of at least
    /// [`DEDICATED_MIN`] is one too. `live` is a device with a live budget: without one the guard
    /// counts this backend's own allocations by their size, so every request is charged that.
    pub(crate) fn commit(
        &self,
        req: &vk::MemoryRequirements,
        location: Location,
        own: bool,
        live: bool,
    ) -> Commit {
        if !live || own || req.size >= DEDICATED_MIN {
            return Commit::Own(req.size);
        }
        self.pooled_commit(req, location)
    }

    /// What a request at `location` sub-allocated by gpu-allocator commits.
    fn pooled_commit(&self, req: &vk::MemoryRequirements, location: Location) -> Commit {
        // No type takes the buffer: gpu-allocator refuses it, so nothing is committed and nothing
        // is lost by charging the request.
        let Some(ty) = self.type_for(location, req.memory_type_bits) else {
            return Commit::Own(req.size);
        };
        let block = self.block_size(ty);
        if req.size > block {
            return Commit::Own(req.size);
        }
        if !self.lost && self.has_room(ty, req.size, req.alignment.max(1)) {
            Commit::InOpenBlock
        } else {
            Commit::NewBlock {
                block,
                request: req.size,
            }
        }
    }

    /// Whether an open block of type `ty` has a free range that holds `size` bytes at `align`.
    /// Only ranges at least `size` long are visited, and any at least `size + align - 1` long
    /// holds it, so the walk stops at the first such range.
    fn has_room(&self, ty: usize, size: u64, align: u64) -> bool {
        self.free
            .range((ty, size, 0, 0)..(ty + 1, 0, 0, 0))
            .any(|&(_, len, start, _)| start.next_multiple_of(align) + size <= start + len)
    }

    /// Record a pooled allocation gpu-allocator placed at `offset` in the block `memory`, of type
    /// `props` (its `memory_properties`), for a buffer that accepts `type_bits`.
    pub(crate) fn allocated(
        &mut self,
        memory: u64,
        props: vk::MemoryPropertyFlags,
        type_bits: u32,
        offset: u64,
        size: u64,
    ) {
        let Some(ty) = self.type_of(props, type_bits) else {
            self.lose("an allocation in no memory type its buffer accepts");
            return;
        };
        let block_size = self.block_size(ty);
        if size > block_size {
            #[cfg(test)]
            self.personal.insert(memory, size);
            return;
        }
        let (free, open) = (&mut self.free, &mut self.open);
        let block = self.blocks.entry(memory).or_insert_with(|| {
            free.insert((ty, block_size, 0, memory));
            open[ty] += 1;
            Block {
                ty,
                size: block_size,
                chunks: BTreeMap::new(),
            }
        });
        if block.ty != ty {
            self.lose("an allocation in a block of another memory type");
            return;
        }
        let before = block.chunks.range(..=offset).next_back();
        if before.is_some_and(|(_, &end)| end > offset) {
            self.lose("an allocation over a live chunk");
            return;
        }
        let start = before.map_or(0, |(_, &end)| end);
        let free_end = block
            .chunks
            .range(offset..)
            .next()
            .map_or(block.size, |(&s, _)| s);
        let end = offset + size;
        if end > free_end || !self.free.remove(&(ty, free_end - start, start, memory)) {
            self.lose("an allocation past its free range");
            return;
        }
        block.chunks.insert(start, end);
        if end < free_end {
            self.free.insert((ty, free_end - end, end, memory));
        }
    }

    /// Record that the pooled allocation at `offset` in the block `memory` was freed. An
    /// allocation the ledger never recorded (one with a block of its own) is ignored.
    pub(crate) fn freed(&mut self, memory: u64, offset: u64) {
        let Some(block) = self.blocks.get_mut(&memory) else {
            #[cfg(test)]
            self.personal.remove(&memory);
            return;
        };
        let ty = block.ty;
        let Some((start, end)) = block
            .chunks
            .range(..=offset)
            .next_back()
            .map(|(&s, &e)| (s, e))
            .filter(|&(_, e)| e > offset)
        else {
            self.lose("a free of no live chunk");
            return;
        };
        block.chunks.remove(&start);
        let before = block
            .chunks
            .range(..start)
            .next_back()
            .map_or(0, |(_, &e)| e);
        let after = block
            .chunks
            .range(end..)
            .next()
            .map_or(block.size, |(&s, _)| s);
        let emptied = block.chunks.is_empty();
        let mut merged = true;
        if before < start {
            merged &= self.free.remove(&(ty, start - before, before, memory));
        }
        if end < after {
            merged &= self.free.remove(&(ty, after - end, end, memory));
        }
        if !merged {
            self.lose("a free beside a free range it did not hold");
            return;
        }
        if emptied && self.open[ty] > 1 {
            self.blocks.remove(&memory);
            self.open[ty] -= 1;
        } else {
            self.free.insert((ty, after - before, before, memory));
        }
    }

    fn lose(&mut self, why: &str) {
        if !self.lost {
            tracing::warn!(
                "[infr] VRAM guard: its copy of gpu-allocator's shared blocks no longer matches \
                 them ({why}); every pooled allocation is charged a whole block from now on"
            );
            self.lost = true;
        }
    }

    /// The open shared blocks of the memory types `counted` accepts (by type index), as (their
    /// bytes, the bytes their live chunks hold, alignment padding included). The difference is
    /// what a live budget counts as used that no sub-allocation holds. `None` once the copy has
    /// lost track of gpu-allocator's blocks, when its figures no longer say anything.
    pub(crate) fn open_blocks(&self, counted: impl Fn(usize) -> bool) -> Option<(u64, u64)> {
        if self.lost {
            return None;
        }
        Some(
            self.blocks
                .values()
                .filter(|b| counted(b.ty))
                .fold((0, 0), |(size, held), b| {
                    let chunks: u64 = b.chunks.iter().map(|(&s, &e)| e - s).sum();
                    (size + b.size, held + chunks)
                }),
        )
    }

    /// Every open block as (size, its chunks as (offset, size) in offset order), in no particular
    /// order: gpu-allocator's report spells its blocks the same way.
    #[cfg(test)]
    pub(crate) fn layouts(&self) -> Vec<(u64, Vec<(u64, u64)>)> {
        self.blocks
            .values()
            .map(|b| {
                let chunks = b.chunks.iter().map(|(&s, &e)| (s, e - s)).collect();
                (b.size, chunks)
            })
            .collect()
    }

    /// The blocks of their own the ledger left out, spelled as gpu-allocator's report spells a
    /// block holding one allocation that fills it.
    #[cfg(test)]
    pub(crate) fn personal_layouts(&self) -> Vec<(u64, Vec<(u64, u64)>)> {
        self.personal
            .values()
            .map(|&size| (size, vec![(0, size)]))
            .collect()
    }

    /// [`PoolLedger::layouts`] of the open blocks of memory type `ty` alone.
    #[cfg(test)]
    pub(crate) fn layouts_of(&self, ty: usize) -> Vec<(u64, Vec<(u64, u64)>)> {
        self.blocks
            .values()
            .filter(|b| b.ty == ty)
            .map(|b| {
                let chunks = b.chunks.iter().map(|(&s, &e)| (s, e - s)).collect();
                (b.size, chunks)
            })
            .collect()
    }

    #[cfg(test)]
    pub(crate) fn is_lost(&self) -> bool {
        self.lost
    }
}

/// What a live allocation is, for the `prof.vram` breakdown by memory type
/// ([`Pool::breakdown`]).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum MemKind {
    /// A gpu-allocator sub-allocation in one of its shared blocks, at the location it asked for.
    Sub(Location),
    /// A gpu-allocator allocation with a block of its own: a dedicated one, or one larger than its
    /// memory type's shared block.
    Own(Location),
    /// A `VkDeviceMemory` the backend allocated and mapped itself (`alloc_vram_mapped`), charged to
    /// `device_used`.
    Mapped,
    /// The same, not charged to `device_used`: the unified-memory spill or a `kv.overflow` host KV
    /// buffer.
    MappedSpill,
    /// The same, not charged to `device_used`: a host-memory upload staging slot the backend
    /// placed itself (`memory.staging_ring` = `system` on a discrete device).
    MappedStaging,
}

/// Bytes in one memory type, of one kind: a single live allocation in [`Pool`]'s record of them,
/// or the sum of every allocation of that type and kind in a [`Breakdown`]. The type is `None`
/// for a gpu-allocator allocation whose properties name no type its buffer accepts (for a pooled
/// one, that loses the ledger too).
pub(crate) type Live = (Option<usize>, MemKind, u64);

/// The live memory a `prof.vram` checkpoint breaks down, read at one instant.
pub(crate) struct Breakdown {
    /// Live bytes by memory type and kind, each pair once.
    pub(crate) live: Vec<Live>,
    /// Each memory type's open shared blocks' bytes, by type index; `None` once the ledger lost
    /// track.
    pub(crate) blocks: Option<Vec<u64>>,
    /// The bytes of every block gpu-allocator's own report lists, shared and own.
    pub(crate) reserved: u64,
}

/// gpu-allocator and the ledger of its shared blocks behind one lock: the only way to allocate
/// from gpu-allocator or free to it, so the two cannot go out of step. Must be dropped before the
/// device it allocates from is destroyed.
pub(crate) struct Pool {
    inner: Mutex<PoolInner>,
    /// `prof.vram`: keep [`PoolInner::live`]. Read outside the lock, so with it off allocating
    /// and freeing pay for this check alone.
    track: bool,
}

struct PoolInner {
    allocator: Allocator,
    ledger: PoolLedger,
    /// With [`Pool::track`] on, every live allocation by its `(VkDeviceMemory, offset)`: its
    /// memory type, kind and bytes, for [`Pool::breakdown`]. Empty with it off.
    live: HashMap<(u64, u64), Live>,
}

impl Pool {
    /// `types` is each of the device's memory types' property flags, by index. `track` keeps the
    /// live allocations [`Pool::breakdown`] reads (`prof.vram`).
    pub(crate) fn new(
        allocator: Allocator,
        types: Vec<vk::MemoryPropertyFlags>,
        track: bool,
    ) -> Self {
        Pool {
            inner: Mutex::new(PoolInner {
                allocator,
                ledger: PoolLedger::new(types),
                live: HashMap::new(),
            }),
            track,
        }
    }

    /// Allocate `requirements` at `location` under the debug label `name`, with gpu-allocator's
    /// `scheme` (dedicated or shared), after `admit` has accepted what it commits
    /// ([`PoolLedger::commit`]; `live` as there). `admit` runs under the pool's lock, so no other
    /// allocation can take the free range it was told about before this one lands in it.
    pub(crate) fn allocate(
        &self,
        name: &str,
        requirements: vk::MemoryRequirements,
        location: Location,
        scheme: AllocationScheme,
        live: bool,
        admit: impl FnOnce(Commit) -> Result<()>,
    ) -> Result<Allocation> {
        let mut inner = self.inner.lock().unwrap();
        let own = scheme != AllocationScheme::GpuAllocatorManaged;
        admit(inner.ledger.commit(&requirements, location, own, live))?;
        let desc = AllocationCreateDesc {
            name,
            requirements,
            location: ga_location(location),
            // `pool` assumes every allocation is linear: gpu-allocator then never moves one off its
            // alignment for the buffer-image granularity.
            linear: true,
            allocation_scheme: scheme,
        };
        let allocation = inner
            .allocator
            .allocate(&desc)
            .map_err(|e| be(format!("gpu_allocator::allocate: {e}")))?;
        let memory = vk::Handle::as_raw(unsafe { allocation.memory() });
        if !allocation.is_dedicated() {
            inner.ledger.allocated(
                memory,
                allocation.memory_properties(),
                desc.requirements.memory_type_bits,
                allocation.offset(),
                allocation.size(),
            );
        }
        if self.track {
            let PoolInner { ledger, live, .. } = &mut *inner;
            let ty = ledger.type_of(
                allocation.memory_properties(),
                desc.requirements.memory_type_bits,
            );
            // gpu-allocator gives a request larger than its type's shared block a block of its
            // own, as it does a dedicated one (`MemoryType::allocate`). `make_buf_ex` makes every
            // such request dedicated today, so this mirrors gpu-allocator for a caller that does
            // not.
            let own = allocation.is_dedicated()
                || ty.is_some_and(|ty| allocation.size() > ledger.block_size(ty));
            let kind = if own {
                MemKind::Own(location)
            } else {
                MemKind::Sub(location)
            };
            live.insert((memory, allocation.offset()), (ty, kind, allocation.size()));
        }
        Ok(allocation)
    }

    /// Return `alloc` to gpu-allocator, and its chunk to the ledger once gpu-allocator has taken it
    /// back. A free gpu-allocator refuses leaves the chunk in both.
    pub(crate) fn free(&self, alloc: Allocation) -> std::result::Result<(), String> {
        let (memory, offset) = (
            vk::Handle::as_raw(unsafe { alloc.memory() }),
            alloc.offset(),
        );
        let mut inner = self
            .inner
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        inner.allocator.free(alloc).map_err(|e| e.to_string())?;
        inner.ledger.freed(memory, offset);
        if self.track {
            inner.live.remove(&(memory, offset));
        }
        Ok(())
    }

    /// Record a `VkDeviceMemory` of `size` bytes in memory type `ty` that the backend allocated
    /// itself, for [`Pool::breakdown`]; balanced by [`Pool::raw_freed`]. Nothing with the
    /// breakdown off.
    pub(crate) fn raw_allocated(
        &self,
        memory: vk::DeviceMemory,
        ty: u32,
        kind: MemKind,
        size: u64,
    ) {
        if self.track {
            self.inner.lock().unwrap().live.insert(
                (vk::Handle::as_raw(memory), 0),
                (Some(ty as usize), kind, size),
            );
        }
    }

    /// Record that the backend is about to free `memory`, recorded by [`Pool::raw_allocated`].
    /// Called while `memory` is still allocated: once it is freed, the driver may hand the same
    /// handle to another thread's allocation, whose record this would then remove.
    pub(crate) fn raw_freed(&self, memory: vk::DeviceMemory) {
        if self.track {
            self.inner
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner)
                .live
                .remove(&(vk::Handle::as_raw(memory), 0));
        }
    }

    /// The live allocations by memory type and kind, the ledger's shared blocks by type and
    /// gpu-allocator's own report, at one instant; `None` with the breakdown off. Walks every live
    /// allocation, and gpu-allocator's report clones a name per allocation: for a `prof.vram`
    /// checkpoint, never for the allocation path.
    pub(crate) fn breakdown(&self) -> Option<Breakdown> {
        if !self.track {
            return None;
        }
        let inner = self
            .inner
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let mut grouped: Vec<Live> = Vec::new();
        for &(ty, kind, bytes) in inner.live.values() {
            match grouped.iter_mut().find(|(t, k, _)| (*t, *k) == (ty, kind)) {
                Some((_, _, sum)) => *sum += bytes,
                None => grouped.push((ty, kind, bytes)),
            }
        }
        let ledger = &inner.ledger;
        let blocks = (0..ledger.types.len())
            .map(|ty| ledger.open_blocks(|t| t == ty).map(|(bytes, _)| bytes))
            .collect();
        Some(Breakdown {
            live: grouped,
            blocks,
            reserved: inner.allocator.generate_report().total_capacity_bytes,
        })
    }

    /// `VkDeviceMemory` blocks gpu-allocator holds, shared and dedicated, off its report: a walk of
    /// every live allocation, never for the allocation path.
    pub(crate) fn blocks(&self) -> u64 {
        self.inner
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .allocator
            .generate_report()
            .blocks
            .len() as u64
    }

    /// [`PoolLedger::open_blocks`] at one instant.
    pub(crate) fn open_blocks(&self, counted: impl Fn(usize) -> bool) -> Option<(u64, u64)> {
        self.inner
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .ledger
            .open_blocks(counted)
    }

    /// `f` over gpu-allocator and the ledger at one instant.
    #[cfg(test)]
    pub(crate) fn inspect<R>(&self, f: impl FnOnce(&Allocator, &PoolLedger) -> R) -> R {
        let inner = self.inner.lock().unwrap();
        f(&inner.allocator, &inner.ledger)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const DL: vk::MemoryPropertyFlags = vk::MemoryPropertyFlags::DEVICE_LOCAL;
    const HOST: vk::MemoryPropertyFlags = vk::MemoryPropertyFlags::from_raw(
        vk::MemoryPropertyFlags::HOST_VISIBLE.as_raw()
            | vk::MemoryPropertyFlags::HOST_COHERENT.as_raw(),
    );
    const REBAR: vk::MemoryPropertyFlags =
        vk::MemoryPropertyFlags::from_raw(DL.as_raw() | HOST.as_raw());
    const ALL: u32 = 0b111;

    /// A discrete card's types as RADV lists them: plain VRAM, host memory, host-visible VRAM.
    fn ledger() -> PoolLedger {
        PoolLedger::new(vec![DL, HOST, REBAR])
    }

    fn req(size: u64, alignment: u64, bits: u32) -> vk::MemoryRequirements {
        vk::MemoryRequirements {
            size,
            alignment,
            memory_type_bits: bits,
        }
    }

    /// The charge for a `GpuOnly` request gpu-allocator sub-allocates, at any size: `commit` sends
    /// only requests below `DEDICATED_MIN` here, and the block arithmetic is clearer at block
    /// scale.
    fn pooled(l: &PoolLedger, size: u64, alignment: u64) -> Commit {
        l.pooled_commit(&req(size, alignment, ALL), Location::GpuOnly)
    }

    const MIB: u64 = 1 << 20;

    /// A pooled request is charged nothing when an open block of its memory type has a free range
    /// that holds it at its alignment, and the whole block it opens otherwise.
    #[test]
    fn pooled_commit_charges_what_gpu_allocator_will_open() {
        let mut l = ledger();
        let first = MIN_DEVICE_BLOCK;
        let new = |block, request| Commit::NewBlock { block, request };
        // Nothing open: the first request opens a block of the minimum size.
        assert_eq!(pooled(&l, 2 * MIB, 256), new(first, 2 * MIB));
        // A request larger than that block is not sub-allocated: it gets a block of its own, and
        // is charged its size.
        assert_eq!(pooled(&l, first + 1, 256), Commit::Own(first + 1));
        // A 100-byte chunk at the start of a block leaves its tail free from byte 100.
        l.allocated(1, DL, ALL, 0, 100);
        assert_eq!(pooled(&l, 2 * MIB, 256), Commit::InOpenBlock);
        // The tail at alignment 256 starts at 256 and ends at the block's end: a request of exactly
        // what is left fits, and one byte more, although shorter than the tail itself, does not.
        // The block that one opens is the next in the doubling, and a request up to it is
        // sub-allocated, though larger than the block that is open.
        assert_eq!(pooled(&l, first - 256, 256), Commit::InOpenBlock);
        assert_eq!(pooled(&l, first - 255, 256), new(2 * first, first - 255));
        assert_eq!(pooled(&l, 2 * first, 256), new(2 * first, 2 * first));
        assert_eq!(pooled(&l, 2 * first + 1, 256), Commit::Own(2 * first + 1));
        // At alignment 4 the tail from byte 100 is all usable.
        assert_eq!(pooled(&l, first - 100, 4), Commit::InOpenBlock);
        assert_eq!(pooled(&l, first - 99, 4), new(2 * first, first - 99));
        // A `GpuOnly` buffer that only the host type takes has no device-local type to go to:
        // gpu-allocator refuses it, so the request is charged its own size. One that only the
        // host-visible VRAM type takes goes there, and that type's block is gpu-allocator's host
        // block.
        assert_eq!(
            l.pooled_commit(&req(MIB, 256, 0b010), Location::GpuOnly),
            Commit::Own(MIB),
            "no device-local type takes it: gpu-allocator refuses it"
        );
        assert_eq!(
            l.pooled_commit(&req(MIB, 256, 0b100), Location::GpuOnly),
            Commit::NewBlock {
                block: MIN_HOST_BLOCK,
                request: MIB
            },
            "only the host-visible VRAM type takes it, and it has no block open"
        );
        // Once a block of the host-visible VRAM type is open, a buffer only that type takes lands
        // in it, although type 0's open block has room too.
        l.allocated(2, REBAR, 0b100, 0, MIB);
        assert_eq!(
            l.pooled_commit(&req(MIB, 256, 0b100), Location::GpuOnly),
            Commit::InOpenBlock
        );
        // Host locations: an upload buffer prefers host-visible VRAM (type 2, whose block is now
        // open); a readback buffer finds no cached type and takes the first host-visible,
        // coherent one (type 1), which has no block open, and a host block.
        assert_eq!(
            l.pooled_commit(&req(MIB, 256, ALL), Location::CpuToGpu),
            Commit::InOpenBlock
        );
        assert_eq!(
            l.pooled_commit(&req(MIB, 256, ALL), Location::GpuToCpu),
            Commit::NewBlock {
                block: MIN_HOST_BLOCK,
                request: MIB
            }
        );
    }

    /// A type's next block doubles from its minimum with each shared block it has open, to its
    /// maximum, and the doubling stops at seven blocks; host-visible and other types have their
    /// own minimum and maximum.
    #[test]
    fn the_next_block_doubles_with_the_blocks_open_up_to_the_type_maximum() {
        let device: Vec<u64> = (0..10).map(|n| memblock_size(false, n) / MIB).collect();
        assert_eq!(device, [4, 8, 16, 32, 64, 128, 256, 256, 256, 256]);
        let host: Vec<u64> = (0..10).map(|n| memblock_size(true, n) / MIB).collect();
        assert_eq!(host, [4, 8, 16, 32, 64, 64, 64, 64, 64, 64]);
        // The ledger opens each block at the size its type's open count gives, by memory type.
        let mut l = ledger();
        for (n, handle) in (1..=4).zip(1u64..) {
            let size = memblock_size(false, n - 1);
            l.allocated(handle, DL, ALL, 0, size);
            assert_eq!(l.open_blocks(|ty| ty == 0).map(|(b, _)| b), {
                Some((0..n).map(|k| memblock_size(false, k)).sum())
            });
        }
        assert_eq!(
            l.layouts().iter().map(|(b, _)| b / MIB).collect::<Vec<_>>(),
            [4, 8, 16, 32]
        );
        assert!(!l.is_lost());
        // A request past the block the type opens next (64 MiB here) is not a shared block's.
        l.allocated(9, DL, ALL, 0, 65 * MIB);
        assert_eq!(l.layouts().len(), 4, "a block of its own is left out");
        assert_eq!(
            l.pooled_commit(&req(65 * MIB, 256, 0b001), Location::GpuOnly),
            Commit::Own(65 * MIB)
        );
    }

    /// The free ranges between chunks are found as well as the tail, frees merge ranges, and an
    /// emptied block stays open (and so has room) while it is its type's last one.
    #[test]
    fn the_ledger_follows_frees_and_keeps_a_types_last_block() {
        let mut l = ledger();
        // Fill the first block with four quarter-blocks; the next one opens at twice its size.
        let first = MIN_DEVICE_BLOCK;
        let second = 2 * first;
        let q = first / 4;
        for i in 0..4 {
            l.allocated(1, DL, ALL, i * q, q);
        }
        assert_eq!(
            pooled(&l, MIB, 256),
            Commit::NewBlock {
                block: second,
                request: MIB
            }
        );
        // Freeing the second quarter opens a hole exactly a quarter long.
        l.freed(1, q);
        assert_eq!(pooled(&l, q, 256), Commit::InOpenBlock);
        assert_eq!(
            pooled(&l, q + 1, 1),
            Commit::NewBlock {
                block: second,
                request: q + 1
            }
        );
        // Freeing the third merges it with the hole: half a block.
        l.freed(1, 2 * q);
        assert_eq!(pooled(&l, 2 * q, 256), Commit::InOpenBlock);
        // A second block, twice the first's size, then both emptied: the first emptied is
        // destroyed, the last one kept, whichever it is and whatever its size.
        l.allocated(2, DL, ALL, 0, second);
        l.freed(1, 0);
        l.freed(1, 3 * q);
        assert_eq!(l.layouts().len(), 1, "block 1 emptied with block 2 open");
        l.freed(2, 0);
        assert_eq!(
            l.layouts(),
            vec![(second, vec![])],
            "the type's last block stays open, empty, the second one opened"
        );
        assert_eq!(pooled(&l, second, 256), Commit::InOpenBlock);
        // The open count fell with the destroyed block: one is open, so the next is the second
        // size again, and a request past it is no longer sub-allocated.
        assert_eq!(pooled(&l, second + 1, 256), Commit::Own(second + 1));
        // A chunk whose alignment padded it: it owns its padding, so freeing it and allocating
        // again sees the same ranges.
        l.allocated(2, DL, ALL, 0, 100);
        l.allocated(2, DL, ALL, 256, 100);
        assert_eq!(
            l.layouts(),
            vec![(second, vec![(0, 100), (100, 256)])],
            "the second chunk starts where the free range did"
        );
        l.freed(2, 0);
        assert_eq!(l.layouts(), vec![(second, vec![(100, 256)])]);
        // A free of an allocation never recorded (one with a block of its own) changes nothing.
        l.freed(99, 0);
        assert!(!l.is_lost());
    }

    /// The class boundaries: a request of `DEDICATED_MIN` or more, one that has memory of its own,
    /// and any request on a device without a live budget are charged their size; below
    /// `DEDICATED_MIN` a pooled request is charged by the block it lands in, and the guard checks a
    /// block it opens even when the request itself is below `VRAM_GUARD_MIN_ALLOC`.
    #[test]
    fn the_commit_rule_at_the_class_boundaries() {
        let mut l = ledger();
        l.allocated(1, DL, ALL, 0, 100);
        let at = |l: &PoolLedger, size, own, live| {
            l.commit(&req(size, 256, ALL), Location::GpuOnly, own, live)
        };
        assert_eq!(
            at(&l, DEDICATED_MIN, false, true),
            Commit::Own(DEDICATED_MIN)
        );
        // One block open, so the next is twice the first: a request just below `DEDICATED_MIN` is
        // still larger, and gets a block of its own.
        assert_eq!(
            at(&l, DEDICATED_MIN - 1, false, true),
            Commit::Own(DEDICATED_MIN - 1)
        );
        // With blocks open up to the one that would be `DEDICATED_MIN` long, it opens that block.
        l.allocated(5, DL, ALL, 0, 100);
        l.allocated(6, DL, ALL, 0, 100);
        assert_eq!(memblock_size(false, 3), DEDICATED_MIN);
        assert_eq!(
            at(&l, DEDICATED_MIN - 1, false, true),
            Commit::NewBlock {
                block: DEDICATED_MIN,
                request: DEDICATED_MIN - 1
            }
        );
        assert_eq!(at(&l, MIB, false, true), Commit::InOpenBlock);
        assert_eq!(at(&l, MIB, true, true), Commit::Own(MIB));
        assert_eq!(at(&l, MIB, false, false), Commit::Own(MIB));
        // The guard's own threshold.
        assert_eq!(Commit::InOpenBlock.checked(), None);
        assert_eq!(Commit::Own(VRAM_GUARD_MIN_ALLOC - 1).checked(), None);
        assert_eq!(
            Commit::Own(VRAM_GUARD_MIN_ALLOC).checked(),
            Some(VRAM_GUARD_MIN_ALLOC)
        );
        let small = VRAM_GUARD_MIN_ALLOC - 1;
        let opens =
            PoolLedger::new(vec![DL]).commit(&req(small, 256, 1), Location::GpuOnly, false, true);
        assert_eq!(
            opens,
            Commit::NewBlock {
                block: MIN_DEVICE_BLOCK,
                request: small
            }
        );
        assert_eq!(opens.checked(), Some(MIN_DEVICE_BLOCK));
    }

    /// The guard's decision (`admits`, which `VulkanBackend::check_vram_commit` makes) sees what
    /// is committed: inside an open block a request is admitted with less room left than its size
    /// (even with none) and without reading the budget; a request that opens a block is admitted
    /// only when the whole block fits, so with room between the request and the block it is
    /// refused. The device tests `a_pooled_buffer_in_an_open_block_is_admitted_below_its_size` and
    /// `a_pooled_buffer_that_opens_a_block_is_refused_by_the_guard` drive the same decision
    /// through `make_buf_ex`.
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

    /// A ledger that finds itself out of step with gpu-allocator stops admitting anything into an
    /// open block: every pooled request is charged a block from then on.
    #[test]
    fn a_ledger_that_loses_track_charges_a_block() {
        let mut l = ledger();
        l.allocated(1, DL, ALL, 0, MIB);
        assert_eq!(pooled(&l, MIB, 256), Commit::InOpenBlock);
        // An allocation on top of a live chunk cannot have come from gpu-allocator.
        l.allocated(1, DL, ALL, MIB / 2, MIB);
        assert!(l.is_lost());
        assert_eq!(
            pooled(&l, MIB, 256),
            Commit::NewBlock {
                block: 2 * MIN_DEVICE_BLOCK,
                request: MIB
            },
            "one block open, so the next is the second size"
        );
    }

    /// `open_blocks` sums only the counted types' blocks, and a chunk carries the alignment
    /// padding before it: gpu-allocator carves a chunk from its free range's start. A lost copy
    /// reports nothing.
    #[test]
    fn open_blocks_counts_the_chosen_types_padded_chunks_until_the_copy_is_lost() {
        let mut l = ledger();
        assert_eq!(l.open_blocks(|_| true), Some((0, 0)));
        l.allocated(1, DL, ALL, 0, 100);
        // Placed at 256 by its alignment, so its chunk starts at 100, where the free range did.
        l.allocated(1, DL, ALL, 256, MIB);
        l.allocated(2, REBAR, 0b100, 0, MIB);
        assert_eq!(
            l.open_blocks(|ty| ty == 0),
            Some((MIN_DEVICE_BLOCK, 256 + MIB)),
            "the plain VRAM type's block alone"
        );
        assert_eq!(
            l.open_blocks(|_| true),
            Some((MIN_DEVICE_BLOCK + MIN_HOST_BLOCK, 256 + 2 * MIB))
        );
        l.freed(1, 0);
        assert_eq!(
            l.open_blocks(|ty| ty == 0),
            Some((MIN_DEVICE_BLOCK, 256 + MIB - 100))
        );
        // An allocation on top of a live chunk loses the copy, and its figures with it.
        l.allocated(1, DL, ALL, 512, MIB);
        assert_eq!(l.open_blocks(|_| true), None);
    }
}

/// The resolved gpu-allocator is the release the mirrored rules were read in: no GPU needed, so a
/// version bump fails here, in every CI run, before any device test could be skipped.
#[cfg(test)]
mod version_tests {
    /// Every version Cargo.lock resolves for gpu-allocator.
    fn resolved_gpu_allocator() -> Vec<String> {
        let lock = include_str!("../../../Cargo.lock");
        lock.split("[[package]]")
            .filter_map(|pkg| {
                let mut name = None;
                let mut version = None;
                for line in pkg.lines() {
                    if let Some(v) = line.strip_prefix("name = ") {
                        name = Some(v.trim_matches('"'));
                    } else if let Some(v) = line.strip_prefix("version = ") {
                        version = Some(v.trim_matches('"'));
                    }
                }
                (name == Some("gpu-allocator")).then(|| version.map(str::to_owned))?
            })
            .collect()
    }

    #[test]
    fn the_mirror_is_of_the_resolved_gpu_allocator() {
        let versions = resolved_gpu_allocator();
        let [resolved] = &versions[..] else {
            panic!(
                "Cargo.lock resolves gpu-allocator {versions:?}, where `pool`'s ledger mirrors \
                 exactly one, {}: the ledger cannot tell which one allocated a block",
                super::MIRRORED_GPU_ALLOCATOR
            );
        };
        assert_eq!(
            resolved,
            super::MIRRORED_GPU_ALLOCATOR,
            "gpu-allocator resolves to {resolved}, but `pool`'s ledger copies the rules of {}: \
             re-read its block sizes (`AllocationSizes::get_memblock_size`, whether \
             `Allocator::new` honours the create info and when a request gets a block of its own), its memory type choice, `FreeListAllocator`'s placement and \
             merging and `MemoryType::free`'s rule for an emptied block in the new source, update \
             the ledger and the module documentation to match, run \
             `ledger_matches_gpu_allocators_blocks` and \
             `predicted_commits_are_what_gpu_allocator_opens` on a GPU, then update \
             `MIRRORED_GPU_ALLOCATOR`",
            super::MIRRORED_GPU_ALLOCATOR,
        );
    }
}

/// The ledger and the guard on a device. GPU tests: run serially, one device at a time, since each
/// reads the process's memory budget.
#[cfg(test)]
mod gpu_tests {
    use std::sync::Arc;

    use infr_core::backend::{Backend, Buffer, BufferUsage};
    use infr_core::config::Config;
    use infr_core::SizeSpec;

    use super::*;
    use crate::{test_config, VkBuffer, VulkanBackend};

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

    /// What the ledger predicts a `usage` buffer of `size` bytes commits now: its requirements
    /// come from a buffer created as `make_buf_ex` creates one, then destroyed.
    fn commit_of(be: &VulkanBackend, size: usize, usage: BufferUsage) -> Commit {
        let req = requirements_of(be, size);
        be.shared
            .pool
            .inspect(|_, l| l.commit(&req, location(usage), false, true))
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

    /// Blocks gpu-allocator's own report lists, shared and dedicated.
    fn reported_blocks(be: &VulkanBackend) -> usize {
        be.shared
            .pool
            .inspect(|a, _| a.generate_report().blocks.len())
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

    /// Holds the ledger's blocks against gpu-allocator's report: every shared block it lists
    /// holds exactly the chunks the ledger has for one of its blocks, of the same size, and the
    /// other way round, including a shared block that one allocation fills. A block of its own
    /// is a single allocation filling it too, so the report spells it the same way: each block
    /// the ledger classed as personal (`PoolLedger::personal_layouts`) is matched one for one with
    /// such a block of the report, and must have one. A single-allocation block the ledger does
    /// not know of is a dedicated allocation (a KV buffer, one of `DEDICATED_MIN` or more, the
    /// backend's own), which the ledger leaves out by design. Returns how many chunks of shared
    /// blocks it compared.
    fn assert_ledger_matches(be: &VulkanBackend, when: &str) -> usize {
        be.shared.pool.inspect(|allocator, ledger| {
            let report = allocator.generate_report();
            assert!(!ledger.is_lost(), "{when}: the ledger lost track");
            let mut theirs: Vec<(u64, Vec<(u64, u64)>)> = report
                .blocks
                .iter()
                .map(|b| {
                    let mut chunks: Vec<(u64, u64)> = report.allocations[b.allocations.clone()]
                        .iter()
                        .map(|a| (a.offset, a.size))
                        .collect();
                    chunks.sort_unstable();
                    (b.size, chunks)
                })
                .collect();
            let ours = ledger.layouts();
            let shared_chunks = ours.iter().map(|(_, c)| c.len()).sum::<usize>();
            // Each block the ledger holds is one of the report's, one for one.
            for (kind, block) in ours.iter().map(|b| ("shared block", b.clone())).chain(
                ledger
                    .personal_layouts()
                    .into_iter()
                    .map(|b| ("block of its own", b)),
            ) {
                let at = theirs.iter().position(|t| *t == block);
                assert!(
                    at.is_some(),
                    "{when}: the ledger's {kind} {block:?} is not in gpu-allocator's report: \
                     {theirs:?}"
                );
                theirs.swap_remove(at.unwrap());
            }
            // What the report has more are dedicated blocks, each a single allocation filling it;
            // any other block is one the ledger should have.
            let strays: Vec<_> = theirs
                .iter()
                .filter(|(size, chunks)| chunks[..] != [(0, *size)])
                .collect();
            assert!(
                strays.is_empty(),
                "{when}: gpu-allocator's blocks the ledger lacks: {strays:?}"
            );
            shared_chunks
        })
    }

    /// Pooled sizes on and off alignment boundaries, up to the largest whose requirements no
    /// alignment rounds up to the dedicated class.
    const SIZES: [usize; 8] = [
        4,
        300,
        4096,
        100_000,
        1 << 20,
        (3 << 20) + 12,
        REQUEST as usize,
        (DEDICATED_MIN - (64 << 10)) as usize,
    ];

    /// Every pooled usage, round-robin over rounds and sizes.
    fn usage_at(round: usize, i: usize) -> BufferUsage {
        match (round + i) % 4 {
            0 | 1 => BufferUsage::Activations,
            2 => BufferUsage::Staging,
            _ => BufferUsage::Readback,
        }
    }

    /// Drop every third buffer, so later rounds land in the holes and frees merge ranges.
    fn free_every_third<T>(live: &mut Vec<T>) {
        let mut i = 0;
        live.retain(|_| {
            i += 1;
            i % 3 != 0
        });
    }

    /// The ledger is gpu-allocator's own layout: after allocations and frees of pooled buffers
    /// in every pooled memory location, at sizes on and off alignment boundaries, every shared
    /// block gpu-allocator reports holds exactly the chunks the ledger has for one of its blocks,
    /// and the other way round, down to a type's last block kept open empty.
    #[test]
    #[ignore = "requires a Vulkan-capable GPU"]
    fn ledger_matches_gpu_allocators_blocks() {
        let be = VulkanBackend::new_with(Arc::new(test_config())).expect("VulkanBackend");
        let compare = |when: &str| assert_ledger_matches(&be, when);
        // Each live buffer with whether the ledger predicted a block of its own for it.
        let mut live = Vec::new();
        for round in 0..4 {
            for (i, &size) in SIZES.iter().enumerate() {
                let usage = usage_at(round, i);
                let own = matches!(commit_of(&be, size, usage), Commit::Own(_));
                live.push((be.make_alloc(size, usage).expect("pooled alloc"), own));
            }
            free_every_third(&mut live);
        }
        let chunks = compare("with buffers live");
        // A buffer is one chunk of a shared block unless it has a block of its own, and nothing
        // else lives in the pool, so the count is exact. Some buffers must have one (they are
        // larger than the block their type opens when made), or the exclusion is untested.
        let own = live.iter().filter(|(_, own)| *own).count();
        assert!(own > 0, "no buffer had a block of its own");
        let personal = be.shared.pool.inspect(|_, l| l.personal_layouts().len());
        assert_eq!(
            personal, own,
            "blocks of their own the ledger recorded against the buffers predicted to have one"
        );
        assert_eq!(
            chunks,
            live.len() - own,
            "chunks of shared blocks against the {} buffers, {own} with a block of their own",
            live.len()
        );
        drop(live);
        compare("with every buffer freed");
        assert!(
            be.shared.pool.inspect(|_, l| !l.layouts().is_empty()),
            "a type's last block stays open"
        );
    }

    /// The guard's central prediction: before every pooled allocation, in every pooled memory
    /// location, at sizes on and off alignment boundaries and across frees that leave holes and
    /// merge ranges, gpu-allocator's own report gains a block exactly when the ledger predicted a
    /// new one, and none when it predicted the buffer lands in an open block. Both outcomes must
    /// occur in a device-local type and in a host-visible one.
    #[test]
    #[ignore = "requires a Vulkan-capable GPU"]
    fn predicted_commits_are_what_gpu_allocator_opens() {
        let be = VulkanBackend::new_with(Arc::new(test_config())).expect("VulkanBackend");
        let mut live = Vec::new();
        // (memory location, opened a block) pairs seen.
        let mut seen = std::collections::BTreeSet::new();
        for round in 0..12 {
            for (i, &size) in SIZES.iter().enumerate() {
                let usage = usage_at(round, i);
                let predicted = commit_of(&be, size, usage);
                let before = reported_blocks(&be);
                live.push(be.make_alloc(size, usage).expect("pooled alloc"));
                let opened = reported_blocks(&be) - before;
                // A request larger than the shared block its type opens next gets a block of its
                // own, which the report lists as one more block, as a shared block it opens.
                let new_block = matches!(predicted, Commit::NewBlock { .. } | Commit::Own(_));
                assert!(
                    matches!(
                        predicted,
                        Commit::InOpenBlock | Commit::NewBlock { .. } | Commit::Own(_)
                    ),
                    "round {round}: a pooled {size} B {usage:?} buffer predicted {predicted:?}"
                );
                assert_eq!(
                    opened,
                    usize::from(new_block),
                    "round {round}: a {size} B {usage:?} buffer predicted {predicted:?}, and \
                     gpu-allocator opened {opened} blocks"
                );
                seen.insert((format!("{:?}", location(usage)), new_block));
            }
            free_every_third(&mut live);
        }
        // A device-local type (GpuOnly) and a host-visible one (CpuToGpu) both open blocks and
        // land in them; readback buffers share a host block construction already opened.
        for (loc, outcomes) in [
            ("GpuOnly", &[false, true][..]),
            ("CpuToGpu", &[false, true][..]),
            ("GpuToCpu", &[false][..]),
        ] {
            for &new_block in outcomes {
                assert!(
                    seen.contains(&(loc.to_string(), new_block)),
                    "no {loc} allocation {} a block: {seen:?}",
                    if new_block { "opened" } else { "landed in" }
                );
            }
        }
    }

    /// A type that holds several shared blocks, each opened at the size its open count gives, and
    /// the emptying of such a type: buffers of three quarters of the first block, so each of the
    /// first blocks takes fewer of them than the one before and the type grows through several
    /// sizes. After every allocation the ledger's blocks are gpu-allocator's, down to their sizes.
    /// Freeing the buffers in the order they were made destroys every block but the last one to
    /// empty, which is the largest, and that one stays open and is reused.
    #[test]
    #[ignore = "requires a Vulkan-capable GPU"]
    fn ledger_follows_blocks_that_grow_and_a_type_that_empties() {
        let be = VulkanBackend::new_with(Arc::new(test_config())).expect("VulkanBackend");
        let size = (MIN_DEVICE_BLOCK / 4 * 3) as usize;
        // The memory type the buffers land in; the backend may hold empty blocks of its own in it
        // (and in others) from construction.
        let req = requirements_of(&be, size);
        let ty = be
            .shared
            .pool
            .inspect(|_, l| l.type_for(Location::GpuOnly, req.memory_type_bits))
            .expect("a device-local type takes the buffers");
        let layouts = || be.shared.pool.inspect(|_, l| l.layouts_of(ty));
        assert!(
            layouts().iter().all(|(_, chunks)| chunks.is_empty()) && layouts().len() <= 1,
            "the type starts with at most one empty block: {:?}",
            layouts()
        );
        let mut live = Vec::new();
        for i in 0..14 {
            live.push(
                be.make_alloc(size, BufferUsage::Activations)
                    .expect("pooled alloc"),
            );
            assert_ledger_matches(&be, &format!("after {} buffers", i + 1));
        }
        let mut grown: Vec<u64> = layouts().into_iter().map(|(s, _)| s).collect();
        grown.sort_unstable();
        let expected: Vec<u64> = (0..grown.len()).map(|n| memblock_size(false, n)).collect();
        assert_eq!(
            grown, expected,
            "each block opened at the size its open count gives"
        );
        assert!(
            grown.len() >= 4,
            "the type grew through several sizes: {grown:?}"
        );
        // Emptied in the order they were made: the first block empties first and goes, and so on,
        // until the newest, largest block empties alone and stays.
        let largest = *grown.last().unwrap();
        for (i, buffer) in live.drain(..).enumerate() {
            drop(buffer);
            assert_ledger_matches(&be, &format!("after {} buffers freed", i + 1));
        }
        assert_eq!(
            layouts(),
            vec![(largest, vec![])],
            "the last block to empty is kept, empty, at its own size"
        );
        let reported_of_largest = be.shared.pool.inspect(|a, _| {
            let report = a.generate_report();
            report.blocks.iter().filter(|b| b.size == largest).count()
        });
        assert!(reported_of_largest >= 1, "gpu-allocator keeps that block");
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
        assert_eq!(layouts(), vec![(largest, vec![(0, size as u64)])]);
        assert_ledger_matches(&be, "after reuse");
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
        let (_filler, left) = fill_to(&be, REQUEST / 2);
        eprintln!("room left {left} B for a pooled {REQUEST} B buffer");
        assert!(
            left < REQUEST,
            "the room ({left} B) must be below the request"
        );
        let blocks = reported_blocks(&be);
        let second = be
            .make_alloc(REQUEST as usize, BufferUsage::Activations)
            .expect("a pooled buffer inside an open block commits nothing");
        assert_eq!(
            reported_blocks(&be),
            blocks,
            "gpu-allocator opened a block for the second buffer"
        );
        drop((first, second));
    }

    /// The mirror: a pooled buffer that no open block has room for opens a whole block, so with
    /// room for the buffer but not for the block, the guard refuses it, naming the block and the
    /// limit, before gpu-allocator asks the driver for anything.
    #[test]
    #[ignore = "requires a Vulkan-capable GPU"]
    fn a_pooled_buffer_that_opens_a_block_is_refused_by_the_guard() {
        let Some(be) = limited(4 * MAX_DEVICE_BLOCK) else {
            return;
        };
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
        let (_filler, left) = fill_to(&be, (REQUEST + block) / 2);
        eprintln!(
            "room left {left} B for a pooled {REQUEST} B buffer that opens a {block} B block"
        );
        assert!(
            (REQUEST..block).contains(&left),
            "the room ({left} B) must hold the request and not its block"
        );
        let blocks = reported_blocks(&be);
        let refused = be
            .make_alloc(REQUEST as usize, BufferUsage::Activations)
            .err()
            .expect("the guard must refuse a block the budget cannot hold")
            .to_string();
        assert!(
            refused.contains("budget exceeded") && refused.contains("the new shared block"),
            "refused by the guard, naming the block: {refused}"
        );
        assert!(refused.contains("INFR_VRAM_LIMIT"), "{refused}");
        assert_eq!(reported_blocks(&be), blocks, "gpu-allocator opened a block");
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

    fn pooled(be: &VulkanBackend) -> u64 {
        be.shared
            .pooled_allocations
            .load(std::sync::atomic::Ordering::Relaxed)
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
        assert!(used_a > used0 && pooled_a == pooled0 + 1);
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
        assert_ledger_matches(&be, "with a buffer held");
        let freed = be.release_recycled();
        assert!(freed > 0);
        assert_eq!(held(&be), 0);
        assert_eq!(device_used(&be), used0, "releasing frees what was held");
        assert_eq!(pooled(&be), pooled0);
        assert_eq!(act_live(&be), live0);
        assert_ledger_matches(&be, "after the release");
    }

    /// The pool's ledger is gpu-allocator's own layout through the cache's whole life: a buffer
    /// held, taken back out, pushed out by the budget, and released all leave the two the same,
    /// and the cache never holds more than its budget.
    #[test]
    #[ignore = "requires a Vulkan-capable GPU"]
    fn ledger_matches_gpu_allocator_after_reuse_eviction_and_release() {
        let be = recycling_backend(1);
        let budget = 1u64 << 20;
        let sizes = [
            300_000usize,
            300_000,
            300_000,
            100_000,
            100_000,
            50_000,
            50_000,
            7_000,
        ];
        for round in 0..3 {
            let live: Vec<_> = sizes
                .iter()
                .map(|&n| be.make_alloc(n, BufferUsage::Activations).expect("alloc"))
                .collect();
            assert_ledger_matches(&be, &format!("round {round}, all live"));
            for (i, buf) in live.into_iter().enumerate() {
                drop(buf);
                assert!(
                    held(&be) <= budget,
                    "{} B held over a budget of {budget} B",
                    held(&be)
                );
                assert_ledger_matches(&be, &format!("round {round}, {} dropped", i + 1));
            }
            // Some of the size mix is gone from the cache by now (their total is over the
            // budget), so the next round takes some from it and allocates the rest.
            assert!(held(&be) > 0);
        }
        let freed_before = device_used(&be);
        assert!(be.release_recycled() > 0);
        assert!(device_used(&be) < freed_before);
        assert_eq!(held(&be), 0);
        assert_ledger_matches(&be, "after the release");
        // A buffer held when the backend goes is freed with it, before its allocator.
        drop(
            be.make_alloc(1 << 14, BufferUsage::Activations)
                .expect("alloc"),
        );
        assert!(held(&be) > 0);
        drop(be);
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

    /// The guard counts the blocks the held buffers keep open: with room for a request but not
    /// for the block it would open, it refuses, and the refusal gives the held buffers back and
    /// tries again, which then lands in a block they emptied.
    #[test]
    #[ignore = "requires a Vulkan-capable GPU"]
    fn a_guard_refusal_drains_the_cache_and_then_succeeds() {
        let Some(be) = limited_with(4 * MAX_DEVICE_BLOCK, recycling_config(64)) else {
            return;
        };
        // Fill the open blocks until the next request would open one of a block's worth the room
        // cannot hold, then drop everything into the cache.
        let mut live = Vec::new();
        let block = loop {
            match commit_of(&be, REQUEST as usize, BufferUsage::Activations) {
                Commit::NewBlock { block, .. } if block >= DEDICATED_MIN => break block,
                Commit::NewBlock { .. } | Commit::InOpenBlock => live.push(
                    be.make_alloc(REQUEST as usize, BufferUsage::Activations)
                        .expect("pooled buffer"),
                ),
                other => panic!("a pooled request charged {other:?}"),
            }
            assert!(live.len() < 1000, "the blocks never filled");
        };
        drop(live);
        assert!(held(&be) > 0, "the buffers are held");

        // Leave room for the request and not for its block. The room is read from the guard's own
        // figure, without the held bytes `alloc_room` adds to it.
        let room = infr_testkit::settle::settled("the guard's room", || {
            crate::vram_info(&be.shared, true).alloc_room()
        });
        let filler = room - (REQUEST + block) / 2;
        assert!(filler >= DEDICATED_MIN);
        let _filler = be
            .make_alloc(filler as usize, BufferUsage::Activations)
            .expect("filler");
        assert!(
            held(&be) > 0,
            "the filler fitted without asking for the cache"
        );
        let blocks = reported_blocks(&be);

        // A size no held buffer has, so the request reaches the allocator, and no open block has
        // room for it: the guard is asked about a new block.
        let size = REQUEST as usize + 4096;
        let want = commit_of(&be, size, BufferUsage::Activations);
        assert!(matches!(want, Commit::NewBlock { .. }), "{want:?}");
        assert!(
            be.check_vram_commit(want).is_err(),
            "without the cache's memory the guard refuses {want:?}"
        );
        assert_eq!(reported_blocks(&be), blocks);

        let buf = be
            .make_alloc(size, BufferUsage::Activations)
            .expect("the refusal gives the held buffers back and the retry fits");
        assert_eq!(held(&be), 0, "the cache was given back");
        assert!(reported_blocks(&be) <= blocks, "no block was opened");
        assert_ledger_matches(&be, "after the guard drained the cache");
        drop(buf);
    }

    /// A reading of the free memory counts the held bytes as available, as an upper bound on the
    /// room they give, and drains nothing: the cache holds the same buffers after it.
    #[test]
    #[ignore = "requires a Vulkan-capable GPU"]
    fn a_reading_of_room_adds_the_held_bytes_and_drains_nothing() {
        let be = recycling_backend(64);
        let buf = be
            .make_alloc(1 << 20, BufferUsage::Activations)
            .expect("alloc");
        drop(buf);
        let held_bytes = held(&be);
        assert!(held_bytes > 0, "the buffer is held");
        // The driver's figure can move between two reads; the sum must hold at some pair.
        let mut last = (0, 0);
        let matched = (0..20).any(|_| {
            let raw = crate::vram_info(&be.shared, true);
            let counted = be.vram();
            last = (raw.available, counted.available);
            counted.available == raw.available.saturating_add(held_bytes).min(raw.total)
        });
        assert!(
            matched,
            "vram() is the guard's available ({}) plus the held {held_bytes} B, up to the total; got {}",
            last.0, last.1
        );
        assert_eq!(held(&be), held_bytes, "a reading drained the cache");
        let _ = be.alloc_room();
        assert_eq!(held(&be), held_bytes, "alloc_room drained the cache");
    }
}
