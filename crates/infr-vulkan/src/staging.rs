//! The staging ring and the copies that go through it, with its price in the budget.

use super::*;

#[cfg_attr(feature = "profile", infr_prof::instrument)]
impl VulkanShared {
    /// Wait for every in-flight staging copy and tear the ring down. Called when the weight-load
    /// scope ends, so all weights are fully resident before any forward is recorded — this is the
    /// synchronization point that replaced the old per-tensor `queue_wait_idle`.
    pub(crate) fn drain_staging_ring(&self) {
        let Some(mut ring) = self
            .staging_ring
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .take()
        else {
            return;
        };
        // A poisoned device may still have work in flight; leak the ring rather than freeing its
        // Vulkan objects or sleeping in `wait_for_reclaim`.
        if self.poisoned() {
            std::mem::forget(ring);
            return;
        }
        let pending: Vec<vk::Fence> = (0..RING_SLOTS)
            .filter(|&i| ring.busy[i])
            .map(|i| ring.fences[i])
            .collect();
        // A failed wait poisons the backend, which the next call reports; the copies may still
        // be running, so the ring is leaked rather than freed under them.
        let drained = pending.is_empty()
            || self
                .wait_fences(&pending, &|| {
                    format!("{} weight-upload staging copies", pending.len())
                })
                .is_ok();
        if self.poisoned() || !drained {
            std::mem::forget(ring);
            return;
        }
        // Bytes of the staging ring that sit on heaps `vram_info` counts (every heap on unified
        // memory, device-local heaps on a discrete card). Sample the uncapped driver availability
        // BEFORE freeing `ring.bufs` so we can wait for drivers whose kernel BO reclaim runs
        // asynchronously after `vkFreeMemory` (e.g. `i915` on Intel UMA).
        let uma = self.caps.unified_memory;
        let counted_ring_bytes: u64 = if self.has_mem_budget {
            ring.bufs
                .iter()
                .filter(|b| {
                    uma || match &b.backing {
                        Backing::Pooled(a, _) => self
                            .pool
                            .memory_flags(a)
                            .contains(vk::MemoryPropertyFlags::DEVICE_LOCAL),
                        Backing::Vram { spilled, .. } => !spilled,
                        Backing::BdaSub(_) | Backing::External { .. } => false,
                    }
                })
                .map(|b| b.mem_size)
                .sum()
        } else {
            0
        };
        let before = (counted_ring_bytes > 0).then(|| uncapped_vram_avail(self));
        // SAFETY: every pending copy was waited and the backend is not poisoned, so no command
        // buffer or fence of the ring is in use; all are this device's. The command pool's external
        // synchronisation is the caller's (`VulkanShared::cmd_pool`).
        unsafe {
            let pool = *self
                .cmd_pool
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            self.device.free_command_buffers(pool, &ring.cmds);
            for f in ring.fences.drain(..) {
                self.device.destroy_fence(f, None);
            }
        }
        // Drop `ring` explicitly before waiting so `ring.bufs` run `vkFreeMemory`.
        drop(ring);
        if let Some(before) = before {
            wait_for_reclaim(
                before,
                counted_ring_bytes,
                || uncapped_vram_avail(self),
                std::thread::sleep,
            );
        }
    }

    /// Wait for every staging-ring copy still in flight, keeping the ring for the rest of the load.
    /// Every recorder calls this before it records ([`recorder::Recorder`]'s constructor), so no
    /// compute recorded inside a weight-load scope can be submitted while a copy into a weight it
    /// may read is outstanding: each copy's trailing barrier orders it before later work on the
    /// queue, and this wait makes it complete, not just queued ahead, before the recording starts.
    /// A lock and a check when no load is running.
    pub(crate) fn settle_staging_ring(&self) -> Result<()> {
        let mut guard = self.staging_ring.lock().unwrap();
        let Some(ring) = guard.as_mut() else {
            return Ok(());
        };
        let pending: Vec<vk::Fence> = (0..RING_SLOTS)
            .filter(|&i| ring.busy[i])
            .map(|i| ring.fences[i])
            .collect();
        if pending.is_empty() {
            return Ok(());
        }
        self.wait_fences(&pending, &|| {
            format!(
                "{} weight-upload staging copies before a recording",
                pending.len()
            )
        })?;
        ring.busy.fill(false);
        Ok(())
    }

    /// Whether a staging-ring copy is still unwaited ([`Self::settle_staging_ring`]).
    #[cfg(test)]
    pub(crate) fn staging_ring_busy(&self) -> bool {
        self.staging_ring
            .lock()
            .unwrap()
            .as_ref()
            .is_some_and(|r| r.busy.iter().any(|&b| b))
    }
}

/// The bytes of the weight-upload staging ring alive on the Vulkan device that owns `buf` (`0`
/// when none is), or `None` for a buffer of another backend or a multi-device wrapper's buffer.
/// For `infr-llama`'s tests that the session's context fit reads the room after the ring is
/// freed; hidden because it is a test hook, not an API.
#[doc(hidden)]
pub fn staging_ring_bytes(buf: &dyn Buffer) -> Option<u64> {
    let vk_buf = buf.as_any().downcast_ref::<VkBuffer>()?;
    let ring = vk_buf.shared.staging_ring.lock().unwrap();
    Some(
        ring.as_ref()
            .map_or(0, |r| r.bufs.iter().map(|b| b.mem_size).sum()),
    )
}

/// Refuse a host-accessed allocation in memory with `flags` that [`host_mappable`] rejects.
/// `what` names the allocation and, where it is known, its memory type.
pub fn check_host_mappable(what: &str, flags: vk::MemoryPropertyFlags) -> Result<()> {
    if host_mappable(flags) {
        return Ok(());
    }
    Err(be(format!(
        "{what}: memory with flags {flags:?} is not host-visible and host-coherent, and this \
         backend reads and writes its mappings without flushing or invalidating them"
    )))
}

/// End `cmd` with a dependency that makes every compute-shader and transfer write submitted
/// before it available to the host. The Vulkan specification requires one (destination stage
/// `HOST`, access `HOST_READ`) before the host reads memory the device wrote, even once the fence
/// has signalled; the AMD drivers measured here have not needed it. Every command buffer whose
/// writes the host reads ends through here: a `one_shot`, and every recorder segment. A barrier's
/// first scope is everything earlier in submission order on the queue, so a host read after the
/// wait for such a buffer covers the work queued before it too. The raw ends left are where the
/// host reads nothing back: the staging ring's host-to-device copies, the tensor-parallel peer
/// copies (`tp_sem.rs`), and [`Recorder::discard`](recorder::Recorder::discard), whose buffer is
/// never submitted.
///
/// # Safety
///
/// `cmd` must be in the recording state, from a pool of `device`'s queue family.
pub unsafe fn end_for_host(
    device: &ash::Device,
    cmd: vk::CommandBuffer,
) -> ash::prelude::VkResult<()> {
    let mb = vk::MemoryBarrier::default()
        .src_access_mask(vk::AccessFlags::SHADER_WRITE | vk::AccessFlags::TRANSFER_WRITE)
        .dst_access_mask(vk::AccessFlags::HOST_READ);
    // SAFETY: the caller's contract (`# Safety` above): `cmd` is recording and of this device. `mb`
    // outlives the call.
    unsafe {
        device.cmd_pipeline_barrier(
            cmd,
            vk::PipelineStageFlags::COMPUTE_SHADER | vk::PipelineStageFlags::TRANSFER,
            vk::PipelineStageFlags::HOST,
            vk::DependencyFlags::empty(),
            &[mb],
            &[],
            &[],
        );
        device.end_command_buffer(cmd)
    }
}

/// Copy `src` into a persistently-mapped destination, in PARALLEL for large buffers.
///
/// For a ReBAR weight the destination is write-combined VRAM across PCIe, where a single core
/// cannot saturate the link (measured ~8.8 GB/s single-threaded on a 7900 XTX / PCIe 4.0 x16).
/// Splitting the copy across cores lets several write-combine streams be in flight at once. Small
/// buffers copy inline — below the threshold the rayon fork/join costs more than it saves.
pub fn copy_to_mapped(src: &[u8], dst: *mut u8) {
    /// Below this, a plain memcpy beats paying for fork/join.
    const PAR_MIN: usize = 4 * 1024 * 1024;
    /// Chunk per task: big enough to amortize scheduling, small enough to spread over cores.
    const PAR_CHUNK: usize = 2 * 1024 * 1024;

    if src.len() < PAR_MIN {
        // SAFETY: the caller's `dst` takes `src.len()` bytes that `src`, borrowed, does not
        // overlap.
        unsafe { std::ptr::copy_nonoverlapping(src.as_ptr(), dst, src.len()) };
        return;
    }
    // `dst` is valid for `src.len()` bytes and the chunks are disjoint, so the per-chunk raw
    // writes never alias. `usize` is carried across the thread boundary because `*mut u8` is
    // not `Send`.
    let base = dst as usize;
    src.par_chunks(PAR_CHUNK).enumerate().for_each(|(i, c)| {
        let off = i * PAR_CHUNK;
        // SAFETY: as above; each chunk writes its own range of them.
        unsafe { std::ptr::copy_nonoverlapping(c.as_ptr(), (base + off) as *mut u8, c.len()) };
    });
}

/// A ring of REUSED, fixed-size staging buffers — the weight-upload path on every device.
///
/// The old path allocated a fresh DEDICATED staging buffer as large as each tensor, memcpy'd into
/// it, submitted a copy, then `vkQueueWaitIdle`'d and freed it — per tensor. That serialized the
/// host memcpy against the DMA and paid an allocate/submit/stall/free cycle 443 times.
///
/// Here the ring is allocated ONCE per load. Big tensors are chunked across slots, and each slot
/// carries its own command buffer + fence, so while slot N's DMA is in flight the host is already
/// memcpy'ing into slot N+1 — the copy engine and the CPU overlap instead of taking turns. A slot
/// is only waited on when it is reused (its fence), never after every tensor. That overlap is the
/// whole point: it hides the PCIe crossing behind a full-speed system-RAM memcpy.
pub struct StagingRing {
    /// Fixed-size host-visible staging slots (`RING_SLOTS` × `RING_SLOT_BYTES`).
    pub(crate) bufs: Vec<VkBuffer>,
    pub(crate) cmds: Vec<vk::CommandBuffer>,
    pub(crate) fences: Vec<vk::Fence>,
    /// Whether slot `i` has work in flight that its fence must be waited on before reuse.
    pub(crate) busy: Vec<bool>,
    pub(crate) next: usize,
}

/// Staging-ring geometry: enough slots to keep the copy engine fed while the host fills the next.
pub const RING_SLOTS: usize = 4;

pub const RING_SLOT_BYTES: usize = 32 * 1024 * 1024;

/// Where the weight-load staging ring's slots are allocated, as `memory.staging_ring` resolves for
/// a device ([`resolve_ring_placement`]).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum RingPlacement {
    /// `Location::CpuToGpu`: the device-local host-visible heap (the BAR) where the slots
    /// fit it, else system memory.
    Bar,
    /// Host-visible system memory outside device-local memory ([`system_ring_type`]), which no
    /// counted heap holds.
    System,
}

/// The placement `memory.staging_ring` (`setting`) gives a device. `lowers_budget` is
/// [`staging_heap_lowers_budget_from`] and the guard's price for the ring doubles
/// ([`VulkanBackend::staging_ring_doubled`]); `has_system_type` is whether the device has a memory
/// type for [`RingPlacement::System`]. `Auto` takes system memory only where the driver lowers
/// the staging heap's budget and the device has such a type, so a device without one keeps the BAR
/// ring it loads with today; `System` is taken as asked, and the load fails naming the setting
/// where there is no type.
pub fn resolve_ring_placement(
    setting: tuning::StagingRing,
    lowers_budget: bool,
    has_system_type: bool,
) -> RingPlacement {
    match setting {
        tuning::StagingRing::Bar => RingPlacement::Bar,
        tuning::StagingRing::System => RingPlacement::System,
        tuning::StagingRing::Auto if lowers_budget && has_system_type => RingPlacement::System,
        tuning::StagingRing::Auto => RingPlacement::Bar,
    }
}

/// The memory type the system-placed ring's slots go in: host-visible and host-coherent, in a
/// heap and a type that are not device-local, and not one of the AMD-only coherent or uncached
/// types (they need `deviceCoherentMemory`, which the backend does not enable). The first type
/// without `HOST_CACHED` is preferred, the write-combined one the CPU fills fastest; a device that
/// offers only a cached type gets that one. `type_bits` is what a storage buffer accepts.
pub fn system_ring_type(mp: &vk::PhysicalDeviceMemoryProperties, type_bits: u32) -> Option<u32> {
    use vk::MemoryPropertyFlags as F;
    let amd = F::DEVICE_COHERENT_AMD | F::DEVICE_UNCACHED_AMD;
    let pick = |avoid: F| {
        (0..mp.memory_type_count).find(|&i| {
            let t = mp.memory_types[i as usize];
            let heap = mp.memory_heaps[t.heap_index as usize];
            type_bits & (1 << i) != 0
                && host_mappable(t.property_flags)
                && !t.property_flags.intersects(F::DEVICE_LOCAL | amd | avoid)
                && !heap.flags.contains(vk::MemoryHeapFlags::DEVICE_LOCAL)
        })
    };
    pick(F::HOST_CACHED).or_else(|| pick(F::empty()))
}

/// How a resident weight load is charged against the device's budget beyond its tensors' bytes,
/// from [`VulkanBackend::weight_load_cost`]. The arena rounds each upload up to `align` and places
/// it first-fit in a block; an upload of at least `block_min` bytes gets a block of exactly its
/// size, and a smaller one shares blocks of `block_min` bytes, so the blocks the small uploads open
/// are never fewer than their rounded total divided by `block_min`, rounded up.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct WeightLoadCost {
    /// The byte alignment of every upload within its block.
    pub align: u64,
    /// The size of a block opened by an upload smaller than it.
    pub block_min: u64,
    /// The upload staging ring's bytes where the memory it is allocated in counts against the
    /// budget [`VulkanBackend::vram`] reports, else `0`. It is allocated at the first weight upload
    /// and freed when the weight-load scope (`Backend::weight_progress`) ends. Priced at what the
    /// guard charges for it ([`staging_ring_price_from`]), which is twice the ring's bytes where
    /// the budget the guard reads for its heap is below the heap's size.
    pub staging: u64,
}

/// Largest `Location::CpuToGpu` (`BufferUsage::Staging`) allocation that lands on a heap
/// counted by `vram_info`.
///
/// Unified-memory devices count every heap, so any staging allocation is charged (`u64::MAX`).
/// On a discrete card the pool (`heapr_vulkan::allocate`, with gpu-allocator 0.28's choice) places
/// a `CpuToGpu` request in the FIRST memory type carrying
/// `HOST_VISIBLE | HOST_COHERENT | DEVICE_LOCAL` unconditionally (without inspecting heap sizes),
/// refuses `size > memory_heaps[heap_index].size` for it without asking the driver, and retries the
/// refusal in the first `HOST_VISIBLE | HOST_COHERENT` type, system RAM (not counted by
/// `vram_info`, e.g. a 256 MiB pager ring on a 246 MiB non-ReBAR BAR). A request that fits the
/// heap stays in it: the block it takes is capped at the heap, so even a heap under the block
/// schedule's first block holds it. A request bigger than the fallback's heap too is refused as
/// too big for it, and nothing is allocated or counted. Returns `0` when no
/// `DEVICE_LOCAL | HOST_VISIBLE | HOST_COHERENT` type exists.
pub fn staging_vram_cap_from(
    unified_memory: bool,
    types: &[(vk::MemoryPropertyFlags, u64)],
) -> u64 {
    if unified_memory {
        return u64::MAX;
    }
    let staging_type = vk::MemoryPropertyFlags::HOST_VISIBLE
        | vk::MemoryPropertyFlags::HOST_COHERENT
        | vk::MemoryPropertyFlags::DEVICE_LOCAL;
    types
        .iter()
        .find(|&&(flags, _)| flags.contains(staging_type))
        .map_or(0, |&(_, heap_size)| heap_size)
}

/// How many bytes of a `bytes`-sized `BufferUsage::Staging` (`Location::CpuToGpu`)
/// allocation count against [`VulkanBackend::vram`] given its BAR / staging capacity `cap`.
pub fn staging_vram_bytes_from(cap: u64, bytes: u64) -> u64 {
    if bytes <= cap {
        bytes
    } else {
        0
    }
}

/// Counted VRAM bytes of the weight-load ring at `placement` given a BAR / staging capacity `cap`:
/// what its geometry takes of `cap` in the BAR; in system memory none on a discrete device, but
/// the whole ring on a unified-memory one (`unified`), where the guard counts every heap.
pub fn weight_ring_counted_bytes(placement: RingPlacement, cap: u64, unified: bool) -> u64 {
    match placement {
        RingPlacement::System if !unified => 0,
        RingPlacement::System => RING_SLOTS as u64 * RING_SLOT_BYTES as u64,
        RingPlacement::Bar => {
            staging_ring_vram_bytes_from(cap, RING_SLOTS as u64, RING_SLOT_BYTES as u64)
        }
    }
}

/// Counted VRAM bytes of a multi-slot staging ring (`slots` separate `slot_bytes` `CpuToGpu`
/// buffers, as `make_staging_ring` allocates) given a BAR / staging capacity `cap`.
pub fn staging_ring_vram_bytes_from(cap: u64, slots: u64, slot_bytes: u64) -> u64 {
    if slot_bytes == 0 {
        return 0;
    }
    (cap / slot_bytes).min(slots).saturating_mul(slot_bytes)
}

/// Whether the budget the guard reads ([`heap_budget`]) for a separate small device-local staging
/// heap is below that heap's own size, from the device's memory properties, one
/// `VK_EXT_memory_budget` reading and the ceilings the guard holds its readings at (`ceiling` is
/// [`heap_ceiling`]).
///
/// The heap is the one the first `HOST_VISIBLE | HOST_COHERENT | DEVICE_LOCAL` memory type is in:
/// the type the pool places a `CpuToGpu` staging allocation on, the same one
/// [`staging_vram_cap_from`] sizes. `false` when the device has no such type, when that heap is
/// the card's own main VRAM heap (`size >= largest_local`, i.e. ReBAR — desktop VRAM usage always
/// puts `heapBudget < heap.size` there without double-charging the ring), or when the reading has
/// no heap for it (a device without the extension).
pub fn staging_heap_budget_below_size_from(
    mp: &vk::PhysicalDeviceMemoryProperties,
    reading: &[(u64, u64)],
    ceiling: impl Fn(usize) -> Option<u64>,
) -> bool {
    let staging = vk::MemoryPropertyFlags::HOST_VISIBLE
        | vk::MemoryPropertyFlags::HOST_COHERENT
        | vk::MemoryPropertyFlags::DEVICE_LOCAL;
    let Some(ty) = (0..mp.memory_type_count as usize)
        .find(|&i| mp.memory_types[i].property_flags.contains(staging))
    else {
        return false;
    };
    let heap = mp.memory_types[ty].heap_index as usize;
    let largest_local = (0..mp.memory_heap_count as usize)
        .filter(|&h| {
            mp.memory_heaps[h]
                .flags
                .contains(vk::MemoryHeapFlags::DEVICE_LOCAL)
        })
        .map(|h| mp.memory_heaps[h].size)
        .max()
        .unwrap_or(0);
    if mp.memory_heaps[heap].size >= largest_local {
        return false;
    }
    reading
        .get(heap)
        .is_some_and(|&(budget, _)| heap_budget(budget, ceiling(heap)) < mp.memory_heaps[heap].size)
}

/// Whether the driver itself lowers the budget of a small staging heap, which is what the
/// MX550's driver (620.85.02) does and what `memory.staging_ring = auto` moves the ring for:
/// the heap the first `HOST_VISIBLE | HOST_COHERENT | DEVICE_LOCAL` type is in is a heap of its
/// own, smaller than the largest device-local heap (a BAR window, not the card's memory), and the
/// driver's RAW `heapBudget` for it, with no ceiling applied, is below its size. The ceilings the
/// guard holds its readings at (`memory.wddm_budget_pct` on Windows) are left out on purpose: under
/// WDDM they put every device-local heap's budget below its size whatever the driver does, which
/// says nothing about the ring. A staging type in the card's own heap (ReBAR) is never this case.
pub fn staging_heap_lowers_budget_from(
    mp: &vk::PhysicalDeviceMemoryProperties,
    reading: &[(u64, u64)],
) -> bool {
    staging_heap_budget_below_size_from(mp, reading, |_| None)
}

/// The device memory the upload staging a load copies through costs the room the guard reports:
/// the price of its `counted` bytes, which is what [`WeightLoadCost::staging`] carries for the
/// weight-load ring. The pager and dense-streaming rings are allocated on the same heap, so they
/// are priced by the same function.
///
/// The guard reads a heap's free figure as `min(heapBudget, ceiling) - heapUsage`, saturated at
/// zero. Where the budget is the whole heap it falls by what is allocated in it, so a ring costs
/// its own bytes. Where the driver reports the budget below the heap's size it also lowers the
/// budget by what is allocated there, so the figure falls by twice the ring's bytes while
/// `budget - usage` stays positive; twice the counted bytes is the upper bound on that fall, and
/// the MX550's reading is recorded in `docs/backlog.md` (`B-MX550-VRAM-RESERVES`).
///
/// Where the ceiling binds (`memory.wddm_budget_pct` of a separate small staging heap on Windows
/// WDDM — ReBAR main VRAM heaps are excluded by the `size < largest_local` guard in
/// `staging_heap_budget_below_size_from`) the budget the guard reads is below the heap's size
/// whatever the driver does with the ring, so the price doubles there too. That is an
/// over-reservation of about one ring's bytes (a little more where the ring is a fraction of the
/// grant), and it is the direction a fit can afford: over-pricing refuses a load the device might
/// have taken, where under-pricing plans into room the guard does not have and strands the load
/// mid-way.
pub fn staging_ring_price_from(counted: u64, budget_below_size: bool) -> u64 {
    if budget_below_size {
        counted.saturating_mul(2)
    } else {
        counted
    }
}

/// Counted VRAM bytes of a `bytes`-sized upload staging ring at `cap` (`staging_vram_bytes_from`)
/// at the price the guard charges for it ([`staging_ring_price_from`]): the seam's pager and
/// dense-streaming rings and the weight-load ring all read this one rule.
pub fn staging_ring_charge_from(cap: u64, bytes: u64, budget_below_size: bool) -> u64 {
    staging_ring_price_from(staging_vram_bytes_from(cap, bytes), budget_below_size)
}

#[cfg_attr(feature = "profile", infr_prof::instrument)]
impl VulkanBackend {
    /// Maximum byte size of a `BufferUsage::Staging` (`Location::CpuToGpu`) allocation that
    /// lands on a heap counted by [`vram`](Self::vram).
    ///
    /// Returns `u64::MAX` on unified-memory devices (every heap is counted); on discrete GPUs,
    /// returns the heap size of the first `DEVICE_LOCAL | HOST_VISIBLE | HOST_COHERENT` memory
    /// type (the BAR), or `0` if none exists. A larger staging buffer falls back to uncounted
    /// host RAM in the pool.
    pub fn staging_vram_cap(&self) -> u64 {
        if self.shared.caps.unified_memory {
            return staging_vram_cap_from(true, &[]);
        }
        // SAFETY: `physical_device` was enumerated from `instance`, the process's, which is never
        // destroyed.
        let mp = unsafe {
            self.shared
                .instance
                .get_physical_device_memory_properties(self.shared.physical_device)
        };
        let mut types = [(vk::MemoryPropertyFlags::empty(), 0u64); vk::MAX_MEMORY_TYPES];
        let n = (mp.memory_type_count as usize).min(vk::MAX_MEMORY_TYPES);
        for (dst, t) in types[..n].iter_mut().zip(&mp.memory_types[..n]) {
            *dst = (
                t.property_flags,
                mp.memory_heaps[t.heap_index as usize].size,
            );
        }
        staging_vram_cap_from(false, &types[..n])
    }

    /// Bytes of a `bytes`-sized `BufferUsage::Staging` allocation that count against
    /// [`vram`](Self::vram): `bytes` when it fits [`staging_vram_cap`](Self::staging_vram_cap),
    /// `0` when it exceeds the BAR and falls back to uncounted host RAM.
    pub fn staging_vram_bytes(&self, bytes: u64) -> u64 {
        staging_vram_bytes_from(self.staging_vram_cap(), bytes)
    }

    /// Device memory `counted` bytes of counted upload staging cost against
    /// [`alloc_room`](Self::alloc_room): [`staging_ring_price_from`] at this device's price
    /// ([`staging_ring_doubled`](Self::staging_ring_doubled)). The price of the weight-load ring.
    fn staging_ring_price(&self, counted: u64) -> u64 {
        staging_ring_price_from(counted, self.staging_ring_doubled())
    }

    /// Whether the guard charges twice for each byte counted on this device's device-local
    /// host-visible staging heap ([`staging_ring_price_from`]): true only for a separate small BAR
    /// window whose budget, as the guard reads it, is below its size, so placing the ring there
    /// lowers the budget by its bytes on top of the usage they add. `false` on unified memory and
    /// on ReBAR discrete cards where the staging type lives in the card's own main VRAM heap,
    /// where the free figure is charged once.
    ///
    /// A caller that prices a ring it sizes itself reads this: the seam's pager and
    /// dense-streaming holdback is a fixed point of the price (`pager_ring_vram_over` in
    /// `infr-llama`), so it applies the price itself rather than pricing one counted figure.
    pub fn staging_ring_doubled(&self) -> bool {
        // On unified memory (and on ReBAR discrete cards, filtered in
        // `staging_heap_budget_below_size_from`) the staging allocation is not on a separate small
        // BAR heap of its own: the free figure is charged once, by the usage it adds.
        !self.shared.caps.unified_memory && self.staging_heap_budget_below_size()
    }

    /// What a resident weight load takes from [`alloc_room`](Self::alloc_room) besides the
    /// tensors' own bytes, as this backend can say before the load: how the resident-BDA arena
    /// places them (see [`WeightLoadCost`]) and the upload staging ring live while they are copied.
    pub fn weight_load_cost(&self) -> WeightLoadCost {
        WeightLoadCost {
            align: BDA_WEIGHT_ALIGN,
            block_min: BDA_BLOCK_MIN.min(self.shared.max_mem_alloc_size),
            staging: self.staging_ring_price(weight_ring_counted_bytes(
                self.weight_ring_placement(),
                self.staging_vram_cap(),
                self.shared.caps.unified_memory,
            )),
        }
    }

    /// Where the weight-load staging ring is allocated on this device: `memory.staging_ring`
    /// resolved by [`resolve_ring_placement`], once. [`weight_load_cost`](Self::weight_load_cost)
    /// prices the ring at this placement and [`make_staging_ring`](Self::make_staging_ring)
    /// allocates it there.
    fn weight_ring_placement(&self) -> RingPlacement {
        *self.shared.ring_placement.get_or_init(|| {
            let setting = self.shared.tuning.staging_ring;
            let auto = setting == tuning::StagingRing::Auto;
            resolve_ring_placement(
                setting,
                auto && self.staging_ring_doubled() && self.staging_heap_lowers_budget(),
                auto && self.system_ring_memory_type().is_some(),
            )
        })
    }

    /// [`staging_heap_lowers_budget_from`] on this device's live reading.
    fn staging_heap_lowers_budget(&self) -> bool {
        let (mp, reading) = memory_reading(&self.shared);
        staging_heap_lowers_budget_from(&mp, &reading)
    }

    /// The memory type of the system-placed ring ([`system_ring_type`]) on this device, if it has
    /// one.
    pub(crate) fn system_ring_memory_type(&self) -> Option<u32> {
        // SAFETY: `physical_device` was enumerated from `instance`, the process's, which is never
        // destroyed.
        let mp = unsafe {
            self.shared
                .instance
                .get_physical_device_memory_properties(self.shared.physical_device)
        };
        let ci = vk::BufferCreateInfo::default()
            .size(4096)
            .usage(BUFFER_USAGE | vk::BufferUsageFlags::SHADER_DEVICE_ADDRESS)
            .sharing_mode(vk::SharingMode::EXCLUSIVE);
        // SAFETY: `ci` is a local, and the buffer is destroyed as soon as its requirements are
        // read, never bound.
        let bits = unsafe {
            let b = self.shared.device.create_buffer(&ci, None).ok()?;
            let bits = self
                .shared
                .device
                .get_buffer_memory_requirements(b)
                .memory_type_bits;
            self.shared.device.destroy_buffer(b, None);
            bits
        };
        system_ring_type(&mp, bits)
    }

    /// `memory.weight_overhead_bp` as this backend resolved it, in parts per ten thousand: the
    /// share the pre-load fit adds to a weight or pager-arena commitment (`VramInfo::
    /// weight_overhead_bp` carries the same value). Read without a driver query.
    pub fn weight_overhead_bp(&self) -> u32 {
        self.shared.tuning.weight_overhead_bp
    }

    /// Whether the driver reports the staging heap's budget, as the guard reads it, below that
    /// heap's own size, which is where it lowers the budget by what is allocated there and the free
    /// figure the guard reads falls by twice what is placed in it
    /// ([`staging_ring_price_from`]).
    fn staging_heap_budget_below_size(&self) -> bool {
        let (mp, reading) = memory_reading(&self.shared);
        staging_heap_budget_below_size_from(&mp, &reading, |heap| heap_ceiling(&self.shared, heap))
    }

    /// Copy `src` into device-local `dst_buf` through the REUSED staging ring (see [`StagingRing`])
    /// — the weight-load path on a device without ReBAR.
    ///
    /// The tensor is chunked across fixed-size slots. For each chunk we wait only on the fence of
    /// the slot we are about to REUSE (not on the queue as a whole), memcpy into it, and submit its
    /// copy. With `RING_SLOTS` slots in flight the host's memcpy for chunk N+1 overlaps the DMA of
    /// chunk N, instead of the old `queue_wait_idle`-after-every-tensor lockstep.
    ///
    /// Uploads are not awaited here. Each copy ends with a barrier to later compute and copies on
    /// the queue; a recorder waits for the copies still in flight before it records
    /// ([`VulkanShared::settle_staging_ring`]), and [`WeightProgress::drop`] drains the ring.
    ///
    /// `dst_base` is added to every chunk's destination offset — `0` for an ordinary weight buffer
    /// (the tensor owns `dst_buf` outright, so its region starts at byte 0), or a resident-BDA
    /// sub-tensor's `sub_offset` when `dst_buf` is actually a whole arena BLOCK shared with other
    /// tensors (see [`Backing::BdaSub`]) — without it every such tensor would land at the block's
    /// byte 0 and overwrite whatever the previous tensor wrote there.
    pub(crate) fn upload_staged_ring(
        &self,
        dst_buf: vk::Buffer,
        dst_base: u64,
        src: &[u8],
    ) -> Result<()> {
        let device = &self.shared.device;
        let mut guard = self.shared.staging_ring.lock().unwrap();
        if guard.is_none() {
            *guard = Some(self.make_staging_ring()?);
        }
        let ring = guard.as_mut().expect("just built");

        let mut off = 0usize;
        while off < src.len() {
            let n = (src.len() - off).min(RING_SLOT_BYTES);
            let i = ring.next;
            ring.next = (ring.next + 1) % RING_SLOTS;

            // Reuse of a slot is the ONLY place we block: wait for its previous copy to land.
            if ring.busy[i] {
                self.shared.wait_fences(&[ring.fences[i]], &|| {
                    "a weight-upload staging copy".to_string()
                })?;
                ring.busy[i] = false;
            }
            // SAFETY: the fence is this ring's and not in flight: a busy slot was just waited.
            unsafe { device.reset_fences(&[ring.fences[i]]) }
                .map_err(|e| be(format!("staging ring reset_fences: {e}")))?;

            let ptr = ring.bufs[i]
                .mapped_ptr()
                .ok_or_else(|| be("staging ring slot is not mapped"))?;
            copy_to_mapped(&src[off..off + n], ptr);

            let cmd = ring.cmds[i];
            // SAFETY: the slot's command buffer is not in flight (waited above); it, the slot's
            // buffer and fence are the ring's. `dst_buf` with `dst_base + src.len()` inside it is
            // what the caller passes (`upload` checks the extent). The ring's lock is held, but the
            // queue's and the pool's external synchronisation is the caller's
            // (`VulkanShared::cmd_pool`). Each copy is waited before a recording reads it
            // (`settle_staging_ring`).
            unsafe {
                device
                    .reset_command_buffer(cmd, vk::CommandBufferResetFlags::empty())
                    .map_err(|e| be(format!("staging ring reset_command_buffer: {e}")))?;
                device
                    .begin_command_buffer(
                        cmd,
                        &vk::CommandBufferBeginInfo::default()
                            .flags(vk::CommandBufferUsageFlags::ONE_TIME_SUBMIT),
                    )
                    .map_err(|e| be(format!("staging ring begin_command_buffer: {e}")))?;
                device.cmd_copy_buffer(
                    cmd,
                    ring.bufs[i].buffer,
                    dst_buf,
                    &[vk::BufferCopy {
                        src_offset: 0,
                        dst_offset: dst_base + off as u64,
                        size: n as u64,
                    }],
                );
                // Make the copy visible to every later compute read and copy on the queue: a
                // recorder opens with no barrier of its own, and its first dispatch may read
                // this weight.
                let mb = vk::MemoryBarrier::default()
                    .src_access_mask(vk::AccessFlags::TRANSFER_WRITE)
                    .dst_access_mask(
                        vk::AccessFlags::SHADER_READ
                            | vk::AccessFlags::SHADER_WRITE
                            | vk::AccessFlags::TRANSFER_READ
                            | vk::AccessFlags::TRANSFER_WRITE,
                    );
                device.cmd_pipeline_barrier(
                    cmd,
                    vk::PipelineStageFlags::TRANSFER,
                    vk::PipelineStageFlags::COMPUTE_SHADER | vk::PipelineStageFlags::TRANSFER,
                    vk::DependencyFlags::empty(),
                    &[mb],
                    &[],
                    &[],
                );
                device
                    .end_command_buffer(cmd)
                    .map_err(|e| be(format!("staging ring end_command_buffer: {e}")))?;

                let cmds = [cmd];
                let submit = vk::SubmitInfo::default().command_buffers(&cmds);
                self.shared.live()?;
                device
                    .queue_submit(self.shared.queue, &[submit], ring.fences[i])
                    .map_err(|e| self.shared.submit_failed(e, "a staging-ring copy"))?;
            }
            ring.busy[i] = true;
            off += n;
        }
        Ok(())
    }

    /// Allocate the staging ring's slots, command buffers and fences — ONCE per load.
    fn make_staging_ring(&self) -> Result<StagingRing> {
        match self.weight_ring_placement() {
            RingPlacement::Bar => self.staging_ring_with(|| {
                self.make_buf(RING_SLOT_BYTES, Location::CpuToGpu, "upload_staging")
            }),
            RingPlacement::System => {
                let ty = self.system_ring_memory_type().ok_or_else(|| {
                    be(
                        "memory.staging_ring = system: this device has no host-visible, \
                        host-coherent memory type outside device-local memory for a storage \
                        buffer; set memory.staging_ring to bar or auto"
                            .to_string(),
                    )
                })?;
                let counted = self.shared.caps.unified_memory;
                self.staging_ring_with(|| self.alloc_host_mapped(RING_SLOT_BYTES, ty, counted))
            }
        }
    }

    /// [`Self::make_staging_ring`] with each slot's buffer made by `slot`, so the placement probe
    /// (`uma_probe.rs`) can put the slots in a memory type of its choosing.
    pub(crate) fn staging_ring_with(
        &self,
        mut slot: impl FnMut() -> Result<VkBuffer>,
    ) -> Result<StagingRing> {
        let device = &self.shared.device;
        let pool = *self.shared.cmd_pool.lock().unwrap();
        // SAFETY: `pool` is this device's command pool; its external synchronisation is the
        // caller's (`VulkanShared::cmd_pool`).
        let cmds = unsafe {
            device.allocate_command_buffers(
                &vk::CommandBufferAllocateInfo::default()
                    .command_pool(pool)
                    .level(vk::CommandBufferLevel::PRIMARY)
                    .command_buffer_count(RING_SLOTS as u32),
            )
        }
        .map_err(|e| be(format!("staging ring allocate_command_buffers: {e}")))?;

        struct RingCleanup<'a> {
            shared: &'a VulkanShared,
            cmds: Vec<vk::CommandBuffer>,
            fences: Vec<vk::Fence>,
        }
        impl Drop for RingCleanup<'_> {
            fn drop(&mut self) {
                let device = &self.shared.device;
                // SAFETY: the fences and command buffers were created here and never submitted.
                unsafe {
                    for f in self.fences.drain(..) {
                        device.destroy_fence(f, None);
                    }
                    if !self.cmds.is_empty() {
                        let pool = *self
                            .shared
                            .cmd_pool
                            .lock()
                            .unwrap_or_else(std::sync::PoisonError::into_inner);
                        device.free_command_buffers(pool, &self.cmds);
                    }
                }
            }
        }
        let mut guard = RingCleanup {
            shared: &self.shared,
            cmds,
            fences: Vec::with_capacity(RING_SLOTS),
        };
        let mut bufs = Vec::with_capacity(RING_SLOTS);
        for _ in 0..RING_SLOTS {
            bufs.push(slot()?);
            guard.fences.push(
                // SAFETY: `device` is live and the create info is a default.
                unsafe { device.create_fence(&vk::FenceCreateInfo::default(), None) }
                    .map_err(|e| be(format!("staging ring create_fence: {e}")))?,
            );
        }
        let cmds = std::mem::take(&mut guard.cmds);
        let fences = std::mem::take(&mut guard.fences);
        Ok(StagingRing {
            bufs,
            cmds,
            fences,
            busy: vec![false; RING_SLOTS],
            next: 0,
        })
    }

    /// Record a single command into a one-shot command buffer, submit it to the compute queue,
    /// and block until it and everything submitted before it have completed (its leading global
    /// barrier, then a bounded wait on its own fence).
    ///
    /// The closure receives the command buffer handle to record into. Not serialised against
    /// other users of the pool — see `VulkanShared::cmd_pool`.
    pub(crate) fn one_shot(&self, f: impl FnOnce(vk::CommandBuffer)) -> Result<()> {
        self.shared.live()?;
        let device = &self.shared.device;
        let pool = *self.shared.cmd_pool.lock().unwrap();

        // SAFETY: `pool` is this device's command pool; its external synchronisation is the
        // caller's (`VulkanShared::cmd_pool`).
        let cmd = unsafe {
            device.allocate_command_buffers(
                &vk::CommandBufferAllocateInfo::default()
                    .command_pool(pool)
                    .level(vk::CommandBufferLevel::PRIMARY)
                    .command_buffer_count(1),
            )
        }
        .map_err(|e| be(format!("allocate_command_buffers: {e}")))?[0];

        struct CmdGuard<'a> {
            shared: &'a VulkanShared,
            cmd: vk::CommandBuffer,
            armed: bool,
        }
        impl Drop for CmdGuard<'_> {
            fn drop(&mut self) {
                if !self.armed {
                    return;
                }
                let pool = *self
                    .shared
                    .cmd_pool
                    .lock()
                    .unwrap_or_else(std::sync::PoisonError::into_inner);
                // SAFETY: the guard is armed only while `cmd` cannot be executing: it was not
                // submitted, or its wait returned.
                unsafe { self.shared.device.free_command_buffers(pool, &[self.cmd]) };
            }
        }
        let mut guard = CmdGuard {
            shared: &self.shared,
            cmd,
            armed: true,
        };

        // SAFETY: `cmd` was just allocated and is not recording.
        unsafe {
            device.begin_command_buffer(
                cmd,
                &vk::CommandBufferBeginInfo::default()
                    .flags(vk::CommandBufferUsageFlags::ONE_TIME_SUBMIT),
            )
        }
        .map_err(|e| be(format!("begin_command_buffer: {e}")))?;

        // A global barrier first, over everything submitted before: the wait below is on THIS
        // submit's fence, not the queue's idle, so this is what still makes its completion imply
        // all earlier compute and transfer work's (the ordering `vkQueueWaitIdle` used to give).
        let mb = vk::MemoryBarrier::default()
            .src_access_mask(vk::AccessFlags::SHADER_WRITE | vk::AccessFlags::TRANSFER_WRITE)
            .dst_access_mask(
                vk::AccessFlags::SHADER_READ
                    | vk::AccessFlags::SHADER_WRITE
                    | vk::AccessFlags::TRANSFER_READ
                    | vk::AccessFlags::TRANSFER_WRITE,
            );
        let stages = vk::PipelineStageFlags::COMPUTE_SHADER | vk::PipelineStageFlags::TRANSFER;
        // SAFETY: `cmd` is recording and `mb` outlives the call.
        unsafe {
            device.cmd_pipeline_barrier(
                cmd,
                stages,
                stages,
                vk::DependencyFlags::empty(),
                &[mb],
                &[],
                &[],
            );
        }

        f(cmd);

        // `download` reads its staging copy on the host once this returns.
        // SAFETY: `cmd` is recording and was allocated from this device's pool.
        unsafe { end_for_host(device, cmd) }.map_err(|e| be(format!("end_command_buffer: {e}")))?;

        let cmds = [cmd];
        // The wait fence rides on this submit. A submit that failed with an ordinary error queued
        // nothing and the buffer is freed; a failure that poisons the backend leaves it to the GPU
        // that may still be executing it: leaked, not freed.
        let waited = self
            .shared
            .submit_wait(&[vk::SubmitInfo::default().command_buffers(&cmds)], &|| {
                "a one-shot command buffer (copy, fill or probe)".to_string()
            });
        if waited.is_err() && self.shared.poisoned() {
            guard.armed = false;
            return waited;
        }
        drop(guard);
        waited
    }

    /// Device-side copy of byte ranges `(src_off, dst_off, bytes)` from `src` into `dst`, in one
    /// `vkCmdCopyBuffer` — no host bounce. Every range is bounds-checked against both buffers;
    /// empty ranges are dropped (Vulkan rejects a zero-size region).
    pub(crate) fn copy_ranges(
        &self,
        src: &dyn Buffer,
        dst: &dyn Buffer,
        ranges: &[(usize, usize, usize)],
    ) -> Result<()> {
        let (s, d) = (as_vk_buf(src)?, as_vk_buf(dst)?);
        // Like `upload`: the copied bytes replace what a dispatch last rounded into `dst`.
        self.shared.precision.forget(d.precision_key());
        // BOTH sides, unlike `upload`/`download` which each have only one device buffer to police.
        // An oversize range here is a `vkCmdCopyBuffer` region that runs off the end of the source
        // and/or the destination — a VUID violation the driver is free to turn into a GPU fault or a
        // silent clobber of whatever sub-tensor happens to sit next in the arena block.
        for &(src_off, dst_off, bytes) in ranges {
            check_extent(
                "copy_buffer",
                "out of",
                src_off.saturating_add(bytes),
                s.size,
            )?;
            check_extent("copy_buffer", "into", dst_off.saturating_add(bytes), d.size)?;
        }
        // `sub_offset` — 0 for every ordinary buffer (all of today's callers pass KV/state
        // Activations buffers, whose handle IS the tensor), but a resident-BDA sub-tensor shares
        // its block's `vk::Buffer` and lives at its offset within it (see `Backing::BdaSub`), so
        // fold each side's `sub_offset` in the same way `upload`/`download`/`fill_buf` do.
        let regions: Vec<vk::BufferCopy> = ranges
            .iter()
            .filter(|&&(_, _, bytes)| bytes > 0)
            .map(|&(src_off, dst_off, bytes)| vk::BufferCopy {
                src_offset: (s.sub_offset + src_off) as u64,
                dst_offset: (d.sub_offset + dst_off) as u64,
                size: bytes as u64,
            })
            .collect();
        if regions.is_empty() {
            return Ok(());
        }
        let (sb, db) = (s.buffer, d.buffer);
        // one_shot's leading barrier and its wait order this copy against prior and later work.
        // SAFETY: `cmd` is recording; every region was checked to lie inside both buffers above,
        // and `one_shot` waits while both are borrowed. That they are buffers of this device is the
        // caller's; nothing checks it.
        self.one_shot(move |cmd| unsafe {
            self.shared.device.cmd_copy_buffer(cmd, sb, db, &regions);
        })
    }
}
