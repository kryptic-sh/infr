//! Where the weight-load staging ring goes and what the VRAM guard charges for it.

use super::*;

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
        (0..reported_types(mp).len() as u32).find(|&i| {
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

impl WeightLoadCost {
    /// The device memory the resident-BDA arena commits for uploads of `units` bytes made in this
    /// order: the sum of the blocks `arena_fit` leaves them in, a block being opened at the
    /// upload's aligned size or `block_min`, whichever is larger. The staging ring is not in it.
    pub fn arena_bytes(&self, units: impl IntoIterator<Item = u64>) -> u64 {
        // `(size, cursor)` of every open block.
        let mut blocks: Vec<(u64, u64)> = Vec::new();
        for unit in units {
            let want = unit.max(1).next_multiple_of(self.align);
            match arena_fit(blocks.iter().copied(), want, self.align) {
                Some((i, off)) => blocks[i].1 = off + want,
                None => blocks.push((want.max(self.block_min), want)),
            }
        }
        blocks.iter().map(|&(size, _)| size).sum()
    }
}

/// Where the resident-BDA arena puts an upload of `want` aligned bytes: the first of its open
/// blocks, each `(size, cursor)`, with room past its cursor, as `(block, offset)`; `None` opens a
/// new one. The one placement rule of the allocation and of its price before the load
/// ([`WeightLoadCost::arena_bytes`]).
pub fn arena_fit(
    blocks: impl Iterator<Item = (u64, u64)>,
    want: u64,
    align: u64,
) -> Option<(usize, u64)> {
    blocks.enumerate().find_map(|(i, (size, cursor))| {
        let off = cursor.next_multiple_of(align);
        (off + want <= size).then_some((i, off))
    })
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
    if bytes <= cap { bytes } else { 0 }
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

/// Whether the budget the guard reads ([`heap_budget`]) for a separate small device-local BAR
/// window (`HeapInfo::is_small_bar_window` in [`MemoryPlan::heaps`]) is below that heap's own
/// size, from the plan's heaps, one `VK_EXT_memory_budget` reading, and the ceilings the guard
/// holds its readings at (`ceiling` is [`heap_ceiling`]).
///
/// `false` when the device has no small BAR window (including ReBAR discrete cards whose main
/// VRAM heap is not marked `is_small_bar_window` — desktop VRAM usage always puts
/// `heapBudget < heap.size` there without double-charging the ring), or when the reading has no
/// heap for it (a device without the extension).
pub fn staging_heap_budget_below_size_from(
    plan: &MemoryPlan,
    reading: &[(u64, u64)],
    ceiling: impl Fn(usize) -> Option<u64>,
) -> bool {
    plan.heaps().iter().any(|h| {
        let heap = h.index as usize;
        h.is_small_bar_window
            && reading
                .get(heap)
                .is_some_and(|&(budget, _)| heap_budget(budget, ceiling(heap)) < h.size)
    })
}

/// Whether the driver itself lowers the budget of a small staging heap, which is what the
/// MX550's driver (620.85.02) does and what `memory.staging_ring = auto` moves the ring for:
/// a separate small BAR window (`HeapInfo::is_small_bar_window`) whose driver-reported RAW
/// `heapBudget`, with no ceiling applied, is below its size. The ceilings the guard holds its
/// readings at (`memory.wddm_budget_pct` on Windows) are left out on purpose: under WDDM they put
/// every device-local heap's budget below its size whatever the driver does, which says nothing
/// about the ring. A staging type in the card's own heap (ReBAR) is never this case.
///
/// Known issue: docs/known-issues.md,
/// "Two frees on the NVIDIA MX550 moved the room about three times their size".
pub fn staging_heap_lowers_budget_from(plan: &MemoryPlan, reading: &[(u64, u64)]) -> bool {
    staging_heap_budget_below_size_from(plan, reading, |_| None)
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
/// the MX550's reading is recorded in `docs/kernel-tuning.md`, "The fit planned room the guard did
/// not have".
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
        let plan = &self.shared.memory_plan;
        let Some(heap_idx) = plan.placement(BufferClass::Staging).heap_index else {
            return 0;
        };
        let Some(heap) = plan.heaps().get(heap_idx as usize) else {
            return 0;
        };
        if heap.counted { heap.size } else { 0 }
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
        let staging = if self
            .shared
            .memory_plan
            .placement(BufferClass::Weights)
            .upload
            == UploadMode::Direct
        {
            0
        } else {
            self.staging_ring_price(weight_ring_counted_bytes(
                self.weight_ring_placement(),
                self.staging_vram_cap(),
                self.shared.caps.unified_memory,
            ))
        };
        WeightLoadCost {
            align: self.bda_weight_align(),
            block_min: BDA_BLOCK_MIN.min(self.shared.max_mem_alloc_size),
            staging,
        }
    }

    /// Where the weight-load staging ring is allocated on this device: `memory.staging_ring`
    /// resolved by [`resolve_ring_placement`], once. [`weight_load_cost`](Self::weight_load_cost)
    /// prices the ring at this placement and [`make_staging_ring`](Self::make_staging_ring)
    /// allocates it there.
    pub(crate) fn weight_ring_placement(&self) -> RingPlacement {
        *self.shared.ring_placement.get_or_init(|| {
            let setting = self.shared.tuning.staging_ring;
            let auto = setting == tuning::StagingRing::Auto;
            let weights_staged = self
                .shared
                .memory_plan
                .placement(BufferClass::Weights)
                .upload
                == UploadMode::Staged;
            resolve_ring_placement(
                setting,
                auto && (weights_staged
                    || (self.staging_ring_doubled() && self.staging_heap_lowers_budget())),
                auto && self.system_ring_memory_type().is_some(),
            )
        })
    }

    /// [`staging_heap_lowers_budget_from`] on this device's live reading.
    fn staging_heap_lowers_budget(&self) -> bool {
        let (_, reading) = memory_reading(&self.shared);
        staging_heap_lowers_budget_from(&self.shared.memory_plan, &reading)
    }

    /// The memory type of the system-placed ring ([`system_ring_type`]) on this device, if it has
    /// one — resolved once at device open in [`MemoryPlan`].
    pub(crate) fn system_ring_memory_type(&self) -> Option<u32> {
        self.shared.memory_plan.system_staging_type()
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
        let (_, reading) = memory_reading(&self.shared);
        staging_heap_budget_below_size_from(&self.shared.memory_plan, &reading, |heap| {
            heap_ceiling(&self.shared, heap)
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const COST: WeightLoadCost = WeightLoadCost {
        align: 256,
        block_min: 64 << 20,
        staging: 0,
    };

    /// Uploads that leave no room for the next commit a block each, a later one that fits an
    /// open block's tail none, and one past the block floor a block of its own size.
    #[test]
    fn the_arena_commits_what_first_fit_leaves_open() {
        let mib = |n: u64| n << 20;
        let bytes = |units: &[u64]| COST.arena_bytes(units.iter().map(|&u| mib(u)));
        assert_eq!(bytes(&[40, 40, 40]), mib(192));
        assert_eq!(bytes(&[40, 40, 20, 20]), mib(128));
        assert_eq!(bytes(&[70, 1]), mib(70 + 64));
        assert_eq!(bytes(&[]), 0);
        assert_eq!(COST.arena_bytes([1]), mib(64));
    }

    /// The cursor is aligned before the upload is placed after it.
    #[test]
    fn an_upload_starts_at_the_aligned_cursor() {
        assert_eq!(arena_fit([(1024, 1)].into_iter(), 768, 256), Some((0, 256)));
        assert_eq!(arena_fit([(1024, 257)].into_iter(), 768, 256), None);
        assert_eq!(
            arena_fit([(512, 512), (1024, 512)].into_iter(), 512, 256),
            Some((1, 512))
        );
    }
}
