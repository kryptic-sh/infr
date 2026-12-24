//! The ceilings the budget readings are held at, and the probe that finds one.

use super::*;

/// Per-heap budget ceilings applied by [`vram_info`], set once when the backend is built.
#[derive(Clone, Debug)]
pub enum BudgetCeiling {
    /// Mesa ANV on unified memory ([`probe_budget_ceiling`]): the driver's reported budget grows
    /// with unwritten allocations, so the ceiling is applied BEFORE [`VramInfo::capped`] so
    /// `used = total - available` reflects this process's real usage.
    AnvTracked(Vec<u64>),
    /// Windows WDDM discrete GPU ([`wddm_discrete_budget_ceiling`]): the driver's `heapUsage` is
    /// honest, while `heapBudget` starts near 97% of physical VRAM when idle and can contract
    /// under heavy allocation. [`VramInfo::capped`] runs on the raw driver reading (so a small
    /// `max_vram` does not mistake the WDDM headroom for already-used VRAM), and `available` is
    /// then clamped to the ceiling, `memory.wddm_budget_pct` of each device-local heap.
    WddmPhysical(Vec<u64>),
}

impl BudgetCeiling {
    pub(super) fn ceilings(&self) -> &[u64] {
        match self {
            Self::AnvTracked(v) | Self::WddmPhysical(v) => v,
        }
    }
}

/// Each allocation [`probe_budget_ceiling`] makes: far above what the desktop moves the free figure
/// by between two readings taken back to back, and small enough to fit any device the backend
/// would run on.
pub const BUDGET_PROBE_BYTES: u64 = 64 << 20;

/// The drop in the free figure one probe allocation must show for the reading to count as
/// following this process's allocations: half the allocation, so a driver that rounds or
/// reports the allocation a little short still counts, while one whose free figure does not move
/// (Mesa ANV) is far below it.
pub const BUDGET_PROBE_THRESHOLD: u64 = BUDGET_PROBE_BYTES / 2;

/// The free figure below which a probe round cannot tell the two kinds of driver apart: the free
/// figure stops at zero on each heap, so with less free than the allocation plus
/// [`BUDGET_PROBE_THRESHOLD`] an honest driver could show a drop under the threshold.
pub const BUDGET_PROBE_MIN_FREE: u64 = BUDGET_PROBE_BYTES + BUDGET_PROBE_THRESHOLD;

/// Allocations [`probe_budget_ceiling`] makes; odd, so the median is one of them.
pub const BUDGET_PROBE_ROUNDS: usize = 3;

/// The per-heap ceilings to hold the budget readings at, or `None` when the driver's free figure
/// already drops by what this process allocates. `read` takes a budget reading
/// ([`heap_reading`]); `allocate` takes [`BUDGET_PROBE_BYTES`] of device memory without writing
/// it, in a memory type of heap `heap`, or `None` when the device refuses, and `free` returns it.
///
/// Each of [`BUDGET_PROBE_ROUNDS`] rounds reads heap `heap`'s free figure (budget less usage)
/// before and after one allocation. Only that heap is measured: the allocation can only move its
/// figure, and free memory on another heap (a discrete card's host heap) says nothing about
/// whether this one has room for the probe to show a drop. Where the median drop is at least
/// [`BUDGET_PROBE_THRESHOLD`], the reading counts this process's allocations, so it is used as it
/// is. Where it is not (Mesa ANV on a unified-memory iGPU, whose budget grows with the usage until
/// the pages are written), the budgets read after the probes are the ceilings: the free figure is
/// then the budget at open less what the process holds now, which drops with every allocation
/// from the moment it is made, and the live budget still lowers it when it falls below that.
///
/// Where the probe cannot tell, the reading is used as it is (`None`): when the allocation is
/// refused (ANV does not back unwritten pages, so a refusal points at an honest driver on a full
/// device), when the probe heap's free figure before a round is below [`BUDGET_PROBE_MIN_FREE`]
/// (on ANV that is under about 107 MiB of host memory available, and the backend then keeps the
/// unheld reading for its life), and when the reading has no heap `heap`.
pub fn budget_ceiling<H>(
    heap: usize,
    read: impl Fn() -> Vec<(u64, u64)>,
    allocate: impl Fn() -> Option<H>,
    free: impl Fn(H),
) -> Option<Vec<u64>> {
    let free_bytes = |r: Vec<(u64, u64)>| {
        r.get(heap)
            .map(|&(budget, usage)| budget.saturating_sub(usage))
    };
    let mut drops = Vec::with_capacity(BUDGET_PROBE_ROUNDS);
    for _ in 0..BUDGET_PROBE_ROUNDS {
        let before = free_bytes(read())?;
        if before < BUDGET_PROBE_MIN_FREE {
            return None;
        }
        let held = allocate()?;
        let after = free_bytes(read()).unwrap_or(before);
        free(held);
        drops.push(before.saturating_sub(after));
    }
    drops.sort_unstable();
    if drops[BUDGET_PROBE_ROUNDS / 2] >= BUDGET_PROBE_THRESHOLD {
        return None;
    }
    Some(read().into_iter().map(|(budget, _)| budget).collect())
}

/// Whether [`probe_budget_ceiling`] runs on a device: only on Mesa ANV with unified memory, the
/// one driver whose free figure is known not to drop with an allocation. Elsewhere the probe could
/// only confirm the reading is honest, and its allocations are not free of effect on every driver
/// (docs/backlog/amdwin-igpu-nan-budget.md).
pub fn budget_probe_applies(probe: &crate::caps::DeviceProbe, unified_memory: bool) -> bool {
    unified_memory
        && probe.driver_id_reported
        && probe.driver_id == vk::DriverId::INTEL_OPEN_SOURCE_MESA
}

/// [`budget_ceiling`] for this device, probed with unwritten allocations in the first
/// device-local memory type and measured on that type's heap. `None` without
/// `VK_EXT_memory_budget`, where the guard counts this backend's own allocations instead
/// (`device_used`), and on a device with no device-local type. Run once, when the backend is
/// built; a ceiling it sets is logged at debug level.
pub fn probe_budget_ceiling(s: &VulkanShared) -> Option<Vec<u64>> {
    if !s.has_mem_budget {
        return None;
    }
    // SAFETY: `physical_device` was enumerated from `instance`, the process's, which is never
    // destroyed.
    let mp = unsafe {
        s.instance
            .get_physical_device_memory_properties(s.physical_device)
    };
    let ty = (0..reported_types(&mp).len() as u32).find(|&i| {
        mp.memory_types[i as usize]
            .property_flags
            .contains(vk::MemoryPropertyFlags::DEVICE_LOCAL)
    })?;
    let heap = mp.memory_types[ty as usize].heap_index as usize;
    let allocate = || {
        let info = vk::MemoryAllocateInfo::default()
            .allocation_size(BUDGET_PROBE_BYTES)
            .memory_type_index(ty);
        // SAFETY: `info` is a local of a non-zero size in a memory type of this device.
        unsafe { s.device.allocate_memory(&info, None) }.ok()
    };
    // SAFETY: `budget_ceiling` hands back only memory `allocate` made, to which nothing is bound.
    let free = |memory| unsafe { s.device.free_memory(memory, None) };
    let ceiling = budget_ceiling(heap, || heap_reading(s), allocate, free);
    tracing::debug!(
        ?ceiling,
        "memory budget ceiling (set where the free figure does not drop with an allocation)"
    );
    ceiling
}

/// Which [`BudgetCeiling`] a device gets, decided before any heap is read.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum CeilingKind {
    /// [`probe_budget_ceiling`]: Mesa ANV on unified memory.
    AnvProbe,
    /// [`wddm_discrete_budget_ceiling`] at this percentage (`memory.wddm_budget_pct`, below 100).
    Wddm(u32),
    /// No ceiling: the driver's reading is used as it is.
    None,
}

/// The [`CeilingKind`] for a device: the ANV probe where [`budget_probe_applies`], else the WDDM
/// cap on a Windows discrete device that reports a memory budget, unless `wddm_pct`
/// (`memory.wddm_budget_pct`) is 100, which holds the budget at the whole heap and so is no cap.
pub fn ceiling_kind(
    windows: bool,
    probe: &crate::caps::DeviceProbe,
    unified_memory: bool,
    has_mem_budget: bool,
    wddm_pct: u32,
) -> CeilingKind {
    if budget_probe_applies(probe, unified_memory) {
        CeilingKind::AnvProbe
    } else if windows && !unified_memory && has_mem_budget && wddm_pct < 100 {
        CeilingKind::Wddm(wddm_pct)
    } else {
        CeilingKind::None
    }
}

/// Per-heap ceilings for a Windows WDDM discrete GPU: each device-local heap is capped at `pct`
/// percent of its size, and non-device-local (host) heaps are left uncapped at `u64::MAX`.
pub fn wddm_discrete_heap_ceilings(heaps: &[(u64, bool)], pct: u32) -> Vec<u64> {
    heaps
        .iter()
        .map(|&(size, device_local)| {
            if device_local {
                (size as u128 * u128::from(pct) / 100) as u64
            } else {
                u64::MAX
            }
        })
        .collect()
}

/// [`wddm_discrete_heap_ceilings`] at `pct` for this device's Vulkan memory heaps: WDDM's
/// `VK_EXT_memory_budget` `heapBudget` starts near 97% of physical VRAM when idle and can contract
/// once a process allocates heavily, so capping the pre-load budget at what the driver keeps
/// granting keeps placement, pager sizing, and the post-load re-clamp aligned. `None` without
/// `VK_EXT_memory_budget`, where the guard counts this backend's own allocations instead.
pub fn wddm_discrete_budget_ceiling(s: &VulkanShared, pct: u32) -> Option<Vec<u64>> {
    if !s.has_mem_budget {
        return None;
    }
    // SAFETY: `physical_device` was enumerated from `instance`, the process's, which is never
    // destroyed.
    let mp = unsafe {
        s.instance
            .get_physical_device_memory_properties(s.physical_device)
    };
    let heaps: Vec<(u64, bool)> = (0..reported_heaps(&mp).len())
        .map(|i| {
            let h = mp.memory_heaps[i];
            (h.size, h.flags.contains(vk::MemoryHeapFlags::DEVICE_LOCAL))
        })
        .collect();
    let ceiling = wddm_discrete_heap_ceilings(&heaps, pct);
    tracing::debug!(
        ?ceiling,
        "memory budget ceiling (Windows WDDM discrete {pct}% device-local heap cap)"
    );
    let idle = heap_reading(s);
    let below_idle = heaps.iter().enumerate().any(|(i, &(_, device_local))| {
        device_local && idle.get(i).is_some_and(|&(budget, _)| ceiling[i] < budget)
    });
    if below_idle {
        tracing::info!(
            "[infr] vulkan: device-local memory budget held at {pct}% of each heap, below the \
             driver's idle budget (memory.wddm_budget_pct; 100 turns the cap off)"
        );
    }
    Some(ceiling)
}
