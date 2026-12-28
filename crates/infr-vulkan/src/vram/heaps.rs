//! The heap readings, and the [`VramInfo`] snapshot made from them.

use super::*;

/// [`VulkanBackend::heap_readings`] of the Vulkan device that owns `buf`, or `None` for a buffer of
/// another backend or a multi-device wrapper's buffer. For `infr-llama`'s tests that show which
/// heap a change in the room came from, at the point the cold init reads it; hidden because it is
/// a test hook, not an API.
#[doc(hidden)]
pub fn heap_readings_of(buf: &dyn Buffer) -> Option<Vec<(u64, bool, u64, u64)>> {
    let vk_buf = buf.as_any().downcast_ref::<VkBuffer>()?;
    Some(heap_readings_from(&vk_buf.shared))
}

/// Each heap's `(size, device-local, heapBudget, heapUsage)`, `0` and `0` without the extension.
pub fn heap_readings_from(s: &VulkanShared) -> Vec<(u64, bool, u64, u64)> {
    let (mp, reading) = memory_reading(s);
    (0..reported_heaps(&mp).len())
        .map(|i| {
            let (budget, usage) = reading.get(i).copied().unwrap_or((0, 0));
            let heap = mp.memory_heaps[i];
            (
                heap.size,
                heap.flags.contains(vk::MemoryHeapFlags::DEVICE_LOCAL),
                budget,
                usage,
            )
        })
        .collect()
}

/// What this process has allocated on every heap, as `VK_EXT_memory_budget` reports it, or `None`
/// on a device without the extension (`has_mem_budget`), whose usage figures are not filled in.
pub fn process_heap_usage(s: &VulkanShared) -> Option<u64> {
    if !s.has_mem_budget {
        return None;
    }
    Some(heap_reading(s).iter().map(|&(_, usage)| usage).sum())
}

/// The device's memory properties and, from the same query, one `VK_EXT_memory_budget` reading:
/// `(heapBudget, heapUsage)` for each heap, in heap order. The reading is empty on a device
/// without the extension (`has_mem_budget`).
pub fn memory_reading(s: &VulkanShared) -> (vk::PhysicalDeviceMemoryProperties, Vec<(u64, u64)>) {
    BudgetSource::of(s).reading()
}

/// What a budget snapshot reads of a backend, apart from its ceiling and limit. All of it is
/// fixed once the backend is built, and none of it belongs to the device the backend created, so
/// a copy can be read without the backend and after it.
#[derive(Clone, Copy)]
pub struct BudgetSource {
    /// The process's instance, which is never destroyed.
    instance: &'static ash::Instance,
    physical_device: vk::PhysicalDevice,
    has_mem_budget: bool,
    uma: bool,
    guard_headroom_mib: u32,
    post_kv_reserve_mib: u32,
    weight_overhead_bp: u32,
}

impl BudgetSource {
    pub fn of(s: &VulkanShared) -> Self {
        Self {
            instance: s.instance,
            physical_device: s.physical_device,
            has_mem_budget: s.has_mem_budget,
            uma: s.caps.unified_memory,
            guard_headroom_mib: s.tuning.guard_headroom_mib,
            post_kv_reserve_mib: s.tuning.post_kv_reserve_mib,
            weight_overhead_bp: s.tuning.weight_overhead_bp,
        }
    }

    /// [`memory_reading`] of this device.
    fn reading(&self) -> (vk::PhysicalDeviceMemoryProperties, Vec<(u64, u64)>) {
        let mut budget = vk::PhysicalDeviceMemoryBudgetPropertiesEXT::default();
        let mut props2 = vk::PhysicalDeviceMemoryProperties2::default();
        if self.has_mem_budget {
            props2 = props2.push_next(&mut budget);
        }
        // SAFETY: `physical_device` was enumerated from `instance`, the process's, which is never
        // destroyed. `budget` is chained only where VK_EXT_memory_budget is there, and outlives
        // the call.
        unsafe {
            self.instance
                .get_physical_device_memory_properties2(self.physical_device, &mut props2)
        };
        let mp = props2.memory_properties;
        let reading = if self.has_mem_budget {
            let heaps = reported_heaps(&mp).len();
            budget.heap_budget[..heaps]
                .iter()
                .copied()
                .zip(budget.heap_usage[..heaps].iter().copied())
                .collect()
        } else {
            Vec::new()
        };
        (mp, reading)
    }

    /// The device as it reads now: what [`vram_info`] gives, from the ceiling and limit it is
    /// handed.
    pub fn snapshot(
        &self,
        apply_ceiling: bool,
        ceiling: Option<&BudgetCeiling>,
        max_vram: Option<SizeSpec>,
    ) -> VramInfo {
        let (mp, reading) = self.reading();
        // The reserves the backend resolved from its tuning, carried on every snapshot it hands
        // out (the pure `vram_info_from` has no tuning of its own, so it fills only the
        // generics).
        let (guard_headroom, post_kv_reserve) = (
            u64::from(self.guard_headroom_mib) << 20,
            u64::from(self.post_kv_reserve_mib) << 20,
        );

        // Discrete: device-local heaps only. UMA: every heap (they are one pool of DDR). The live
        // VK_EXT_memory_budget figure is used on BOTH — it is what accounts for other processes,
        // and on a shared-memory part that matters more, not less: a second infr holding 21 GiB
        // of the same DDR is exactly the thing a UMA guard must see.
        let heaps: Vec<HeapSnapshot> = reported_heaps(&mp)
            .iter()
            .enumerate()
            .map(|(i, heap)| HeapSnapshot {
                size: heap.size,
                device_local: heap.flags.contains(vk::MemoryHeapFlags::DEVICE_LOCAL),
                reading: reading.get(i).copied(),
            })
            .collect();
        VramInfo {
            guard_headroom,
            post_kv_reserve,
            weight_overhead_bp: self.weight_overhead_bp,
            ..vram_info_from(
                &heaps,
                self.has_mem_budget,
                self.uma,
                apply_ceiling,
                ceiling,
                max_vram,
            )
        }
    }
}

/// [`memory_reading`]'s budget reading alone.
pub(super) fn heap_reading(s: &VulkanShared) -> Vec<(u64, u64)> {
    memory_reading(s).1
}

/// Heap `i`'s ceiling ([`VulkanShared::budget_ceiling`]), if this device has one.
pub fn heap_ceiling(s: &VulkanShared, i: usize) -> Option<u64> {
    s.budget_ceiling.get()?.as_ref()?.ceilings().get(i).copied()
}

/// The budget one heap's reading gives the guard: `heapBudget` held at or below `ceiling` (see
/// [`VulkanShared::budget_ceiling`]). What the free figure and every price derived from it read.
pub fn heap_budget(budget: u64, ceiling: Option<u64>) -> u64 {
    budget.min(ceiling.unwrap_or(u64::MAX))
}

/// The free bytes one heap's budget reading leaves: `budget` less `usage`, with the budget held at
/// or below `ceiling` ([`heap_budget`]) and the result at or below the heap's `size`. The budget is
/// a ceiling on what the process may hold, not free bytes; the clamp to the heap size keeps a
/// driver that reports usage past the heap (RADV on an APU, once something has oversubscribed the
/// synthetic split) from handing back a bogus figure.
pub fn heap_free(budget: u64, usage: u64, size: u64, ceiling: Option<u64>) -> u64 {
    heap_budget(budget, ceiling).saturating_sub(usage).min(size)
}

/// Free bytes on the DEVICE-LOCAL heaps alone — what the UMA spill decision keys off (unlike
/// [`vram_info`]'s UMA figure, which spans every heap). Live VK_EXT_memory_budget when present, so
/// a device-local heap another process has filled reads as full here too; otherwise the heap size
/// minus this process's tracked device-local bytes (`device_used`; UMA-spilled bytes never touch
/// `device_used`, so they are correctly excluded).
pub fn device_local_room(s: &VulkanShared) -> u64 {
    let (mp, reading) = memory_reading(s);
    let (mut size, mut avail) = (0u64, 0u64);
    let heaps = reported_heaps(&mp);
    for (i, heap) in heaps.iter().enumerate() {
        if heap.flags.contains(vk::MemoryHeapFlags::DEVICE_LOCAL) {
            size += heap.size;
            if let Some(&(budget, usage)) = reading.get(i) {
                avail += heap_free(budget, usage, heap.size, heap_ceiling(s, i));
            }
        }
    }
    if s.has_mem_budget {
        avail
    } else {
        size.saturating_sub(s.device_used.load(Ordering::Relaxed))
    }
}

/// One Vulkan memory heap's size, device-local flag, and optional `(budget, usage)` reading.
#[derive(Clone, Copy)]
pub struct HeapSnapshot {
    pub(crate) size: u64,
    pub(crate) device_local: bool,
    pub(crate) reading: Option<(u64, u64)>,
}

/// Whether the allocation guard counts a heap: every heap on unified memory, the device-local
/// heaps alone on a discrete card (see [`vram_info`]). Every reading that has to agree with the
/// guard (`vram_info_from`'s sums, [`VulkanShared::release_reclaimable`]'s wait) selects heaps
/// through it.
pub fn heap_counted(uma: bool, device_local: bool) -> bool {
    uma || device_local
}

/// Pure helper for [`vram_info`]: combines per-heap [`HeapSnapshot`] readings with an optional
/// [`BudgetCeiling`] and `max_vram`.
///
/// - [`BudgetCeiling::AnvTracked`]: ceiling is applied before [`VramInfo::capped`] so ANV's
///   growing budget does not hide this process's usage.
/// - [`BudgetCeiling::WddmPhysical`]: [`VramInfo::capped`] runs on the raw driver reading so a
///   small `max_vram` sees real driver usage instead of treating the WDDM headroom as
///   already-used VRAM; `available` is then clamped to the `memory.wddm_budget_pct` physical
///   ceiling when `apply_ceiling` is true.
pub fn vram_info_from(
    heaps: &[HeapSnapshot],
    live: bool,
    uma: bool,
    apply_ceiling: bool,
    budget_ceiling: Option<&BudgetCeiling>,
    max_vram: Option<SizeSpec>,
) -> VramInfo {
    let mut total = 0u64;
    let mut driver_avail = 0u64;
    let mut held_avail = 0u64;
    for (i, heap) in heaps.iter().enumerate() {
        if heap_counted(uma, heap.device_local) {
            total += heap.size;
            let (raw_free, capped_free) = match heap.reading {
                Some((budget, usage)) => {
                    let raw = heap_free(budget, usage, heap.size, None);
                    let ceil = apply_ceiling
                        .then(|| budget_ceiling.and_then(|c| c.ceilings().get(i).copied()))
                        .flatten();
                    (raw, heap_free(budget, usage, heap.size, ceil))
                }
                None => (heap.size, heap.size),
            };
            driver_avail += raw_free;
            held_avail += capped_free;
        }
    }
    match (apply_ceiling, budget_ceiling) {
        (true, Some(BudgetCeiling::WddmPhysical(_))) => {
            let mut info = VramInfo {
                total,
                available: driver_avail,
                live,
                uma,
                ..VramInfo::default()
            }
            .capped(max_vram);
            info.available = info.available.min(held_avail);
            info
        }
        _ => VramInfo {
            total,
            available: held_avail,
            live,
            uma,
            ..VramInfo::default()
        }
        .capped(max_vram),
    }
}

/// Device memory info for a backend's shared state — the body of [`VulkanBackend::vram`],
/// factored out so scopes that only hold the `Arc<VulkanShared>` (e.g. [`prof_vram_session_init`]
/// and [`VulkanShared::drain_staging_ring`]) can read it too.
///
/// WHICH HEAPS COUNT — the whole point of this function, and the difference between refusing a
/// model the box could run and TDR-ing one it could not:
///
/// DISCRETE card — device-local heaps ONLY. The other heap is host RAM reachable over PCIe (GTT).
/// It is NOT capacity: RADV happily accepts a device-local allocation past the VRAM heap's size and
/// quietly spills the excess into GTT — MEASURED on a 7900 XTX, where a 41 GiB run of 1 GiB
/// device-local allocations succeeded and landed as `mem_info_vram_used` 23.08 GiB +
/// `mem_info_gtt_used` 18.01 GiB. Every byte on the GTT side is then read across PCIe at a fraction
/// of VRAM bandwidth. Counting it would turn a clean load error into a mysteriously slow model, so
/// the guard budgets device-local alone. THIS IS THE PRE-EXISTING BEHAVIOR AND MUST NOT CHANGE.
///
/// UNIFIED-MEMORY part (an APU — see [`Capabilities::unified_memory`]) — ALL heaps. There is no
/// VRAM here to spill out of; both heaps are the same DDR, and for capacity the driver's split
/// between them is bookkeeping, not physics. How fast each heap reads is the driver's: the AMD
/// Windows driver reads its host-visible types at a fraction of its device-local one
/// (`docs/perf/vulkan-uma-memory.md`), and no read bandwidth was measured under RADV. MEASURED on
/// RADV RAPHAEL_MENDOCINO: it advertises a 21.47 GiB "DEVICE_LOCAL" heap and a 10.73 GiB
/// host-visible one, which sum to EXACTLY `mem_info_vram_total` (2 GiB carveout) +
/// `mem_info_gtt_total` (30.20 GiB) — RADV synthesizes the device-local heap as 2/3 of (carveout +
/// GTT). The same 41 GiB device-local probe on that device landed as `mem_info_gtt_used` 30.01 GiB
/// and `mem_info_vram_used` 1.03 GiB: the "device-local" heap IS system RAM through the GART, and
/// the 2 GiB carveout is not where the weights go. So the honest capacity is the SUM of the heaps,
/// and budgeting against the device-local slice alone refuses models (gemma-4-31B UD-Q5_K_XL: 20.37
/// GiB of weights against a 21.22 GiB budget) that fit the machine with room to spare.
///
/// Counting the overflow heap is only half of it — `probe_uma_overflow_type` is what lets bytes
/// actually LAND there once the device-local heap is full. Above the summed budget the failure mode
/// is the same on both classes (the driver oversubscribes and starts evicting), which is why the
/// guard exists at all — it just now guards the right number on each.
///
/// `apply_ceiling` selects the device's budget ceiling ([`VulkanShared::budget_ceiling`]), as every
/// admission and sizing decision does; without it the snapshot is the driver's reading as it is.
pub fn vram_info(s: &VulkanShared, apply_ceiling: bool) -> VramInfo {
    vram_info_with_limit(s, apply_ceiling, s.max_vram)
}

/// [`vram_info`] with an explicit `max_vram` override (`None` ignores `s.max_vram`).
pub(super) fn vram_info_with_limit(
    s: &VulkanShared,
    apply_ceiling: bool,
    max_vram: Option<SizeSpec>,
) -> VramInfo {
    let ceiling = s.budget_ceiling.get().and_then(Option::as_ref);
    BudgetSource::of(s).snapshot(apply_ceiling, ceiling, max_vram)
}

/// The heaps the guard counts ([`vram_info`]'s choice: device-local on a discrete card, every
/// heap on unified memory), read once: their memory properties, whether a heap is counted, their
/// total size and the driver's raw `VK_EXT_memory_budget` `(budget, usage)` summed over them
/// (`None` without the extension).
pub struct CountedHeaps {
    pub(crate) mp: vk::PhysicalDeviceMemoryProperties,
    pub(crate) counted: Vec<bool>,
    pub(crate) total: u64,
    pub(crate) reading: Option<(u64, u64)>,
}

impl CountedHeaps {
    pub(crate) fn read(s: &VulkanShared) -> Self {
        let (mp, reading) = memory_reading(s);
        let uma = s.caps.unified_memory;
        let counted: Vec<bool> = reported_heaps(&mp)
            .iter()
            .map(|h| heap_counted(uma, h.flags.contains(vk::MemoryHeapFlags::DEVICE_LOCAL)))
            .collect();
        let on = |h: &usize| counted[*h];
        let total = (0..counted.len())
            .filter(on)
            .map(|h| mp.memory_heaps[h].size)
            .sum();
        let reading = (!reading.is_empty()).then(|| {
            (0..counted.len())
                .filter(on)
                .fold((0, 0), |(b, u), h| (b + reading[h].0, u + reading[h].1))
        });
        Self {
            mp,
            counted,
            total,
            reading,
        }
    }

    /// Per memory type, by index, whether its heap is counted.
    pub(crate) fn counted_types(&self) -> Vec<bool> {
        reported_types(&self.mp)
            .iter()
            .map(|t| self.counted[t.heap_index as usize])
            .collect()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_memory_type_takes_its_heaps_counted_flag() {
        let mut mp = vk::PhysicalDeviceMemoryProperties {
            memory_type_count: 4,
            ..Default::default()
        };
        for (ty, heap) in [0, 1, 1, 2].into_iter().enumerate() {
            mp.memory_types[ty].heap_index = heap;
        }
        let heaps = |counted: [bool; 3]| CountedHeaps {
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
