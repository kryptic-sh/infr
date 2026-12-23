//! `VramInfo`, the budget readings and ceilings, and the VRAM checkpoints.

use super::*;

/// Device memory snapshot from [`VulkanBackend::vram`]. `available` is live free bytes when
/// `live` is true (VK_EXT_memory_budget present), otherwise it equals `total` (best-effort).
///
/// WHICH HEAPS THIS COUNTS depends on the device class (see `vram_info`): device-local only on a
/// discrete card, ALL heaps on a unified-memory part where they are the same physical DDR.
#[derive(Clone, Copy, Debug)]
pub struct VramInfo {
    pub total: u64,
    pub available: u64,
    pub live: bool,
    /// True when this snapshot counted every heap because the device has unified memory (see
    /// [`Capabilities::unified_memory`]) — only affects how the guard words its error.
    pub uma: bool,
    /// The device's own `total` when `kernels.vulkan.vram_limit` (`INFR_VRAM_LIMIT`) capped this
    /// snapshot below it; `None` when nothing was capped. [`VramInfo::limit_note`] labels the
    /// figures where this crate prints them (the allocation guard's refusal, the `prof.vram`
    /// post-load line) and where `infr-llama` prints them (the `ctx clamp` warning and the "no
    /// usable KV cache fits" refusal); the startup log, `infr devices`, `infr tune show` and
    /// `infr serve`'s `/status` report the configured limit and the device's real total directly.
    pub limited_from: Option<u64>,
    /// The configured `kernels.vulkan.vram_limit` (`INFR_VRAM_LIMIT`) resolved to bytes against
    /// the device's real total whenever a limit is set, even if it is at or above that total and
    /// therefore did not cap `total`; `None` when no limit is configured.
    pub configured_limit: Option<u64>,
    /// Device memory this backend holds that nothing uses, which [`available`](Self::available)
    /// counts as room but the allocation guard counts as in use: the activation buffers held for
    /// reuse (`recycle.rs`, up to `kernels.vulkan.act_recycle_mb`) and, on a device that reports
    /// a live budget, the pool's empty device-local blocks (each memory type's last block, and
    /// those `memory.retain_mib` keeps). Both are still allocated; the guard gives them back only
    /// when an allocation needs them (held buffers come back to the device only with the blocks
    /// every buffer of which is free; empty blocks are destroyed whole). [`alloc_room`] therefore
    /// leaves it out — a plan that counted it as room plans memory the guard refuses — and the
    /// `INFR_KV_OVERFLOW` placement and the unified-memory spill give it back before they send a
    /// buffer off the device for want of it. Zero until the backend has allocated something.
    /// [`VulkanBackend::vram`] sets it; a snapshot built without one carries zero.
    ///
    /// [`alloc_room`]: Self::alloc_room
    /// [`VulkanBackend::vram`]: VulkanBackend::vram
    pub held: u64,
    /// The headroom below the true heap that the allocation guard and the KV-first placement
    /// share (`memory.guard_headroom_mib`), as this backend resolved it. The one value every
    /// headroom subtraction reads: [`alloc_room`](Self::alloc_room) and the guard's own budget.
    pub guard_headroom: u64,
    /// The device memory a live session commits after its KV cache (pipelines, descriptor pools,
    /// command buffers), as this backend resolved `memory.post_kv_reserve_mib`. The seam holds it
    /// back from the post-load re-clamp and every placement budget that follows the cache.
    pub post_kv_reserve: u64,
    /// The share of a weight or pager-arena commitment the pre-load fit adds for first-fit arena
    /// tails and the driver's own memory, in parts per ten thousand
    /// (`memory.weight_overhead_bp`), as this backend resolved it. Every fit and placement that
    /// prices a weight load reads it from here.
    pub weight_overhead_bp: u32,
}

impl Default for VramInfo {
    /// A zero snapshot carrying the generic reserves (`memory.guard_headroom_mib`,
    /// `memory.post_kv_reserve_mib` and `memory.weight_overhead_bp` at their defaults), for code
    /// that has no live reading of its own and for tests.
    fn default() -> Self {
        Self {
            total: 0,
            available: 0,
            live: false,
            uma: false,
            limited_from: None,
            configured_limit: None,
            held: 0,
            guard_headroom: GENERIC_RESERVE,
            post_kv_reserve: GENERIC_RESERVE,
            weight_overhead_bp: GENERIC_WEIGHT_OVERHEAD_BP,
        }
    }
}

impl VramInfo {
    /// The device's real total memory in bytes, before any `kernels.vulkan.vram_limit` cap.
    pub fn device_total(&self) -> u64 {
        self.limited_from.unwrap_or(self.total)
    }

    /// Bytes a new device-local allocation may still take before `VulkanBackend::check_vram_budget`
    /// REFUSES it: this snapshot's free figure minus the unused memory it reports as held
    /// ([`held`](Self::held)) and minus the headroom it carries
    /// ([`guard_headroom`](Self::guard_headroom), resolved from `memory.guard_headroom_mib`).
    ///
    /// **The ONE ceiling every sizing decision budgets against** — the context-fit math
    /// (`SeamModel::kv_fit_ctx`) and the placement sweeps (`vulkan_moe_binder`'s residency /
    /// streaming / MoE-expert budgets) all derive their budget from THIS function, so a planner
    /// cannot place bytes the allocator will refuse. Budgeting against the raw `available` plans
    /// past what can ever be handed out, which surfaces as an allocation failure mid-prefill — the
    /// worst possible place to find out.
    ///
    /// It is a method on the SNAPSHOT rather than on the backend so the seam's placement helpers
    /// are unit-testable without a GPU (they take a `VramInfo` and derive the ceiling themselves);
    /// [`VulkanBackend::alloc_room`] is the live-device spelling of the same thing.
    pub fn alloc_room(&self) -> u64 {
        self.available
            .saturating_sub(self.held)
            .saturating_sub(self.guard_headroom)
    }

    /// This snapshot as a device with `limit` bytes would report it: `total` becomes the limit and
    /// `available` the limit less what is already in use, so the bytes in use are unchanged and
    /// the free figure only ever drops. A limit at or above `total` leaves `total`, `available`
    /// and `limited_from` unchanged while still recording `configured_limit`; `None` returns the
    /// snapshot unchanged with `configured_limit: None`.
    pub(crate) fn capped(self, limit: Option<SizeSpec>) -> VramInfo {
        let Some(spec) = limit else {
            return VramInfo {
                configured_limit: None,
                ..self
            };
        };
        let configured = spec.resolve(self.total);
        if configured >= self.total {
            return VramInfo {
                configured_limit: Some(configured),
                ..self
            };
        }
        let used = self.total.saturating_sub(self.available);
        VramInfo {
            total: configured,
            available: configured.saturating_sub(used),
            limited_from: Some(self.total),
            configured_limit: Some(configured),
            ..self
        }
    }

    /// `" (limited from <device total> by INFR_VRAM_LIMIT)"` when this snapshot was capped, else
    /// empty: the label a message printing this snapshot's figures appends to them.
    pub fn limit_note(&self) -> String {
        match self.limited_from {
            Some(real) => format!(" (limited from {} by INFR_VRAM_LIMIT)", fmt_bytes(real)),
            None => String::new(),
        }
    }
}

/// Refuse a `kernels.vulkan.vram_limit` of zero bytes, from any layer (the environment layer
/// already refuses it with its own message): a limit of nothing is never meant, and it would turn
/// every allocation into a refusal rather than switching the limit off.
pub(crate) fn check_vram_limit(limit: Option<SizeSpec>) -> Result<()> {
    match limit {
        Some(SizeSpec::Bytes(0)) => Err(be(
            "kernels.vulkan.vram_limit is 0 bytes: a limit must leave the device some memory \
             (unset it to run without one)"
                .to_string(),
        )),
        _ => Ok(()),
    }
}

/// The bytes `limit` (`kernels.vulkan.vram_limit`, a percentage of `total`) leaves a device whose
/// guard counts `total` bytes: `None` when there is no limit or it is at or above `total`, where it
/// changes nothing. A limit never raises a figure.
pub(crate) fn vram_cap(limit: Option<SizeSpec>, total: u64) -> Option<u64> {
    let cap = limit?.resolve(total);
    (cap < total).then_some(cap)
}

/// Per-heap budget ceilings applied by [`vram_info`], set once when the backend is built.
#[derive(Clone, Debug)]
pub(crate) enum BudgetCeiling {
    /// Mesa ANV on unified memory ([`probe_budget_ceiling`]): the driver's reported budget grows
    /// with unwritten allocations, so the ceiling is applied BEFORE [`VramInfo::capped`] so
    /// `used = total - available` reflects this process's real usage.
    AnvTracked(Vec<u64>),
    /// Windows WDDM discrete GPU ([`wddm_discrete_budget_ceiling`]): the driver's `heapUsage` is
    /// honest, while `heapBudget` starts near 97% of physical VRAM when idle and can contract
    /// under heavy allocation. [`VramInfo::capped`] runs on the raw driver reading (so a small
    /// `vram_limit` does not mistake the WDDM headroom for already-used VRAM), and `available` is
    /// then clamped to the ceiling, `memory.wddm_budget_pct` of each device-local heap.
    WddmPhysical(Vec<u64>),
}

impl BudgetCeiling {
    fn ceilings(&self) -> &[u64] {
        match self {
            Self::AnvTracked(v) | Self::WddmPhysical(v) => v,
        }
    }
}

/// Log a `prof.vram` checkpoint line labelled `at` for the Vulkan device that owns `buf`; nothing
/// for a buffer of another backend, nor for a tensor-, expert- or pipeline-parallel backend's
/// wrapper buffer, which this does not unwrap into its ranks. The caller checks `prof.vram`
/// first.
///
/// For `infr-llama`'s seam, which holds the backend only as `&dyn Backend` and has its own
/// points to mark (the context fit after the weight load): any buffer of the session reaches the
/// device's shared state, so this needs no `Backend` method. Hidden because it is a profiling
/// hook, not an API.
#[doc(hidden)]
pub fn prof_vram_checkpoint(buf: &dyn Buffer, at: &'static str) {
    if let Some(vk_buf) = buf.as_any().downcast_ref::<VkBuffer>() {
        vram_checkpoint(&vk_buf.shared, at, false);
    }
}

/// Log the `prof.vram` lines for a session whose one-time init has finished, for the Vulkan device
/// that owns `buf`: the live `post-load vram in use` figure, from which the VRAM-audit residual
/// math (in use minus the weights and KV estimate) starts, and the `after the session init`
/// checkpoint. Nothing for a buffer of another backend or a multi-device wrapper's buffer, as
/// [`prof_vram_checkpoint`]. The caller checks `prof.vram` first.
#[doc(hidden)]
pub fn prof_vram_session_init(buf: &dyn Buffer) {
    let Some(vk_buf) = buf.as_any().downcast_ref::<VkBuffer>() else {
        return;
    };
    let v = vram_info(&vk_buf.shared, false);
    tracing::info!(
        "post-load vram in use: {:.2} GiB of {:.2} GiB{} ({})",
        v.total.saturating_sub(v.available) as f64 / (1u64 << 30) as f64,
        v.total as f64 / (1u64 << 30) as f64,
        v.limit_note(),
        if v.live { "live" } else { "tracked" },
    );
    vram_checkpoint(&vk_buf.shared, "after the session init", false);
}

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
pub(crate) fn heap_readings_from(s: &VulkanShared) -> Vec<(u64, bool, u64, u64)> {
    let (mp, reading) = memory_reading(s);
    (0..mp.memory_heap_count as usize)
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
pub(crate) fn process_heap_usage(s: &VulkanShared) -> Option<u64> {
    if !s.has_mem_budget {
        return None;
    }
    Some(heap_reading(s).iter().map(|&(_, usage)| usage).sum())
}

/// Each allocation [`probe_budget_ceiling`] makes: far above what the desktop moves the free figure
/// by between two readings taken back to back, and small enough to fit any device the backend
/// would run on.
pub(crate) const BUDGET_PROBE_BYTES: u64 = 64 << 20;

/// The drop in the free figure one probe allocation must show for the reading to count as
/// following this process's allocations: half the allocation, so a driver that rounds or
/// reports the allocation a little short still counts, while one whose free figure does not move
/// (Mesa ANV) is far below it.
pub(crate) const BUDGET_PROBE_THRESHOLD: u64 = BUDGET_PROBE_BYTES / 2;

/// The free figure below which a probe round cannot tell the two kinds of driver apart: the free
/// figure stops at zero on each heap, so with less free than the allocation plus
/// [`BUDGET_PROBE_THRESHOLD`] an honest driver could show a drop under the threshold.
pub(crate) const BUDGET_PROBE_MIN_FREE: u64 = BUDGET_PROBE_BYTES + BUDGET_PROBE_THRESHOLD;

/// Allocations [`probe_budget_ceiling`] makes; odd, so the median is one of them.
pub(crate) const BUDGET_PROBE_ROUNDS: usize = 3;

/// The device's memory properties and, from the same query, one `VK_EXT_memory_budget` reading:
/// `(heapBudget, heapUsage)` for each heap, in heap order. The reading is empty on a device
/// without the extension (`has_mem_budget`).
pub(crate) fn memory_reading(
    s: &VulkanShared,
) -> (vk::PhysicalDeviceMemoryProperties, Vec<(u64, u64)>) {
    let mut budget = vk::PhysicalDeviceMemoryBudgetPropertiesEXT::default();
    let mut props2 = vk::PhysicalDeviceMemoryProperties2::default();
    if s.has_mem_budget {
        props2 = props2.push_next(&mut budget);
    }
    unsafe {
        s.instance
            .get_physical_device_memory_properties2(s.physical_device, &mut props2)
    };
    let mp = props2.memory_properties;
    let reading = if s.has_mem_budget {
        let heaps = mp.memory_heap_count as usize;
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

/// [`memory_reading`]'s budget reading alone.
fn heap_reading(s: &VulkanShared) -> Vec<(u64, u64)> {
    memory_reading(s).1
}

/// Heap `i`'s ceiling ([`VulkanShared::budget_ceiling`]), if this device has one.
pub(crate) fn heap_ceiling(s: &VulkanShared, i: usize) -> Option<u64> {
    s.budget_ceiling.get()?.as_ref()?.ceilings().get(i).copied()
}

/// The budget one heap's reading gives the guard: `heapBudget` held at or below `ceiling` (see
/// [`VulkanShared::budget_ceiling`]). What the free figure and every price derived from it read.
pub(crate) fn heap_budget(budget: u64, ceiling: Option<u64>) -> u64 {
    budget.min(ceiling.unwrap_or(u64::MAX))
}

/// The free bytes one heap's budget reading leaves: `budget` less `usage`, with the budget held at
/// or below `ceiling` ([`heap_budget`]) and the result at or below the heap's `size`. The budget is
/// a ceiling on what the process may hold, not free bytes; the clamp to the heap size keeps a
/// driver that reports usage past the heap (RADV on an APU, once something has oversubscribed the
/// synthetic split) from handing back a bogus figure.
pub(crate) fn heap_free(budget: u64, usage: u64, size: u64, ceiling: Option<u64>) -> u64 {
    heap_budget(budget, ceiling).saturating_sub(usage).min(size)
}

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
pub(crate) fn budget_ceiling<H>(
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
/// (B-WIN-IGPU-NAN-BUDGET).
pub(crate) fn budget_probe_applies(probe: &crate::caps::DeviceProbe, unified_memory: bool) -> bool {
    unified_memory
        && probe.driver_id_reported
        && probe.driver_id == vk::DriverId::INTEL_OPEN_SOURCE_MESA
}

/// [`budget_ceiling`] for this device, probed with unwritten allocations in the first
/// device-local memory type and measured on that type's heap. `None` without
/// `VK_EXT_memory_budget`, where the guard counts this backend's own allocations instead
/// (`device_used`), and on a device with no device-local type. Run once, when the backend is
/// built; a ceiling it sets is logged at debug level.
pub(crate) fn probe_budget_ceiling(s: &VulkanShared) -> Option<Vec<u64>> {
    if !s.has_mem_budget {
        return None;
    }
    let mp = unsafe {
        s.instance
            .get_physical_device_memory_properties(s.physical_device)
    };
    let ty = (0..mp.memory_type_count).find(|&i| {
        mp.memory_types[i as usize]
            .property_flags
            .contains(vk::MemoryPropertyFlags::DEVICE_LOCAL)
    })?;
    let heap = mp.memory_types[ty as usize].heap_index as usize;
    let allocate = || {
        let info = vk::MemoryAllocateInfo::default()
            .allocation_size(BUDGET_PROBE_BYTES)
            .memory_type_index(ty);
        unsafe { s.device.allocate_memory(&info, None) }.ok()
    };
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
pub(crate) enum CeilingKind {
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
pub(crate) fn ceiling_kind(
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
pub(crate) fn wddm_discrete_heap_ceilings(heaps: &[(u64, bool)], pct: u32) -> Vec<u64> {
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
pub(crate) fn wddm_discrete_budget_ceiling(s: &VulkanShared, pct: u32) -> Option<Vec<u64>> {
    if !s.has_mem_budget {
        return None;
    }
    let mp = unsafe {
        s.instance
            .get_physical_device_memory_properties(s.physical_device)
    };
    let heaps: Vec<(u64, bool)> = (0..mp.memory_heap_count as usize)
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

/// Free bytes on the DEVICE-LOCAL heaps alone — what the UMA spill decision keys off (unlike
/// [`vram_info`]'s UMA figure, which spans every heap). Live VK_EXT_memory_budget when present, so
/// a device-local heap another process has filled reads as full here too; otherwise the heap size
/// minus this process's tracked device-local bytes (`device_used`; UMA-spilled bytes never touch
/// `device_used`, so they are correctly excluded).
pub(crate) fn device_local_room(s: &VulkanShared) -> u64 {
    let (mp, reading) = memory_reading(s);
    let (mut size, mut avail) = (0u64, 0u64);
    let heaps = &mp.memory_heaps[..mp.memory_heap_count as usize];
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

/// Human byte count for the budget guard's error, in the LARGEST unit that keeps a significant
/// digit. A fixed `{:.2} GiB` printed "0.00 GiB requested" for anything under ~5 MiB — a guard
/// error that reads as nonsense exactly when it fires on a small allocation (the last straw on a
/// budget the big tensors already filled).
pub(crate) fn fmt_bytes(b: u64) -> String {
    const KIB: u64 = 1 << 10;
    const MIB: u64 = 1 << 20;
    const GIB: u64 = 1 << 30;
    match b {
        b if b >= GIB => format!("{:.2} GiB", b as f64 / GIB as f64),
        b if b >= MIB => format!("{:.1} MiB", b as f64 / MIB as f64),
        b if b >= KIB => format!("{:.1} KiB", b as f64 / KIB as f64),
        b => format!("{b} B"),
    }
}

/// One Vulkan memory heap's size, device-local flag, and optional `(budget, usage)` reading.
#[derive(Clone, Copy)]
pub(crate) struct HeapSnapshot {
    pub(crate) size: u64,
    pub(crate) device_local: bool,
    pub(crate) reading: Option<(u64, u64)>,
}

/// Whether the allocation guard counts a heap: every heap on unified memory, the device-local
/// heaps alone on a discrete card (see [`vram_info`]). Every reading that has to agree with the
/// guard (`vram_info_from`'s sums, [`VulkanShared::release_recycled`]'s wait) selects heaps
/// through it.
pub(crate) fn heap_counted(uma: bool, device_local: bool) -> bool {
    uma || device_local
}

/// Pure helper for [`vram_info`]: combines per-heap [`HeapSnapshot`] readings with an optional
/// [`BudgetCeiling`] and `vram_limit`.
///
/// - [`BudgetCeiling::AnvTracked`]: ceiling is applied before [`VramInfo::capped`] so ANV's
///   growing budget does not hide this process's usage.
/// - [`BudgetCeiling::WddmPhysical`]: [`VramInfo::capped`] runs on the raw driver reading so a
///   small `vram_limit` sees real driver usage instead of treating the WDDM headroom as
///   already-used VRAM; `available` is then clamped to the `memory.wddm_budget_pct` physical
///   ceiling when `apply_ceiling` is true.
pub(crate) fn vram_info_from(
    heaps: &[HeapSnapshot],
    live: bool,
    uma: bool,
    apply_ceiling: bool,
    budget_ceiling: Option<&BudgetCeiling>,
    vram_limit: Option<SizeSpec>,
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
            .capped(vram_limit);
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
        .capped(vram_limit),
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
pub(crate) fn vram_info(s: &VulkanShared, apply_ceiling: bool) -> VramInfo {
    vram_info_with_limit(s, apply_ceiling, s.vram_limit)
}

/// [`vram_info`] with an explicit `vram_limit` override (`None` ignores `s.vram_limit`).
fn vram_info_with_limit(
    s: &VulkanShared,
    apply_ceiling: bool,
    vram_limit: Option<SizeSpec>,
) -> VramInfo {
    let (mp, reading) = memory_reading(s);
    let uma = s.caps.unified_memory;
    // The two reserves this backend resolved from its tuning, carried on every snapshot it hands
    // out (the pure `vram_info_from` has no tuning of its own, so it fills only the generics).
    let (guard_headroom, post_kv_reserve) = (
        u64::from(s.tuning.guard_headroom_mib) << 20,
        u64::from(s.tuning.post_kv_reserve_mib) << 20,
    );

    // Discrete: device-local heaps only. UMA: every heap (they are one pool of DDR). The live
    // VK_EXT_memory_budget figure is used on BOTH — it is what accounts for other processes, and
    // on a shared-memory part that matters more, not less: a second infr holding 21 GiB of the
    // same DDR is exactly the thing a UMA guard must see.
    let heaps: Vec<HeapSnapshot> = mp.memory_heaps[..mp.memory_heap_count as usize]
        .iter()
        .enumerate()
        .map(|(i, heap)| HeapSnapshot {
            size: heap.size,
            device_local: heap.flags.contains(vk::MemoryHeapFlags::DEVICE_LOCAL),
            reading: reading.get(i).copied(),
        })
        .collect();
    let ceiling = s.budget_ceiling.get().and_then(Option::as_ref);
    VramInfo {
        guard_headroom,
        post_kv_reserve,
        weight_overhead_bp: s.tuning.weight_overhead_bp,
        ..vram_info_from(
            &heaps,
            s.has_mem_budget,
            uma,
            apply_ceiling,
            ceiling,
            vram_limit,
        )
    }
}

/// Raw live driver availability (`budget - usage`) on counted heaps with neither the backend's
/// budget ceiling (`apply_ceiling = false`) nor `vram_limit` (`None`) applied.
///
/// Both clamps must stay off here: a tight `INFR_VRAM_LIMIT` saturating `available` at `0` would
/// hide a post-free reclaim, and on Mesa ANV (`BudgetCeiling::AnvTracked`), raw `heapBudget` sits
/// above `ceiling` while the staging ring is live — clamping `before` down to `ceiling` makes the
/// transient `-128 MiB` dip on `drop(ring)` look like an immediate fake rise equal to
/// `raw_budget - ceiling`, exiting [`wait_for_reclaim`] before `i915` reclaims the freed pages.
pub(crate) fn uncapped_vram_avail(s: &VulkanShared) -> u64 {
    vram_info_with_limit(s, false, None).available
}

/// Polling cadence and cap for [`wait_for_reclaim`]: 2 ms per step, 100 ms cap.
pub(crate) const RECLAIM_POLL_INTERVAL: std::time::Duration = std::time::Duration::from_millis(2);

pub(crate) const RECLAIM_POLL_MAX_STEPS: usize = 50;

/// Wait until the driver's live `VK_EXT_memory_budget` availability reflects at least
/// fifteen-sixteenths of `counted_ring_bytes` freed since `before`, polling every
/// [`RECLAIM_POLL_INTERVAL`] up to [`RECLAIM_POLL_MAX_STEPS`] times.
///
/// The 15/16 threshold (120 MiB for a 128 MiB ring) is strictly above
/// `(RING_SLOTS - 1) / RING_SLOTS` (3/4 = 96 MiB for 4 x 32 MiB slots), so all four ring BOs must
/// reclaim before returning (on RADV / `amdgpu` async TTM reclaim, a 3/4 threshold exited with the
/// 4th 32 MiB slot still unreclaimed in `heapBudget`), while still tolerating up to 1/16 (8 MiB)
/// of concurrent desktop VRAM noise without stalling to the 100 ms timeout.
///
/// Drivers that update `VK_EXT_memory_budget` synchronously on `vkFreeMemory` (such as NVIDIA)
/// satisfy the check on the first read and return with zero sleeps. Drivers whose kernel BO
/// reclaim runs asynchronously on a workqueue (Intel Xe1 under Mesa ANV / `i915` UMA drops both
/// `heapUsage` and `heapBudget` at +0 ms and returns the freed `shmem` pages to `MemAvailable`
/// ~2 ms later; RADV / `amdgpu` TTM reclaim returns freed BOs asynchronously) settle before the
/// post-load context fit reads the room.
pub(crate) fn wait_for_reclaim(
    before: u64,
    counted_ring_bytes: u64,
    mut read_avail: impl FnMut() -> u64,
    mut sleep: impl FnMut(std::time::Duration),
) {
    let target = counted_ring_bytes * 15 / 16;
    if target == 0 {
        return;
    }
    for step in 0..=RECLAIM_POLL_MAX_STEPS {
        if read_avail().saturating_sub(before) >= target {
            return;
        }
        if step < RECLAIM_POLL_MAX_STEPS {
            sleep(RECLAIM_POLL_INTERVAL);
        }
    }
}

/// What the `prof.vram` checkpoints ([`vram_checkpoint`]) and per-forward samples
/// ([`vram_sample_forward`]) remember between lines: which of the once-only checkpoints have
/// logged, how many forwards were sampled, and the running maxima. Touched only with `prof.vram`
/// on.
#[derive(Default)]
pub(crate) struct VramCheckpoints {
    /// The first forward has logged (see [`ForwardClock::observe`]).
    pub(crate) forward: AtomicBool,
    /// Forwards sampled so far; a sample's index is its count at the time.
    forwards: AtomicU64,
    /// The highest figures any checkpoint or forward sample saw.
    peaks: Mutex<VramPeaks>,
}

/// Where a `prof.vram` reading was taken: a named checkpoint, or the `n`th forward sample.
#[derive(Clone, Copy)]
pub(crate) enum VramAt {
    Checkpoint(&'static str),
    Forward(u64),
}

impl std::fmt::Display for VramAt {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            VramAt::Checkpoint(at) => write!(f, "'{at}'"),
            VramAt::Forward(n) => write!(f, "forward {n}"),
        }
    }
}

/// The running maxima of [`VramCheckpoints`], each with where it was reached. A driver without
/// `VK_EXT_memory_budget` leaves `usage` and `untallied` empty.
#[derive(Default)]
pub(crate) struct VramPeaks {
    pub(crate) usage: Option<(u64, VramAt)>,
    pub(crate) device_used: Option<(u64, VramAt)>,
    /// `usage − device_used`.
    pub(crate) untallied: Option<(i64, VramAt)>,
}

impl VramPeaks {
    pub(crate) fn note(&mut self, usage: Option<u64>, device_used: u64, at: VramAt) {
        fn raise<T: PartialOrd + Copy>(peak: &mut Option<(T, VramAt)>, v: T, at: VramAt) {
            if peak.is_none_or(|(p, _)| v > p) {
                *peak = Some((v, at));
            }
        }
        raise(&mut self.device_used, device_used, at);
        if let Some(usage) = usage {
            raise(&mut self.usage, usage, at);
            raise(&mut self.untallied, usage as i64 - device_used as i64, at);
        }
    }
}

/// The heaps the guard counts ([`vram_info`]'s choice: device-local on a discrete card, every
/// heap on unified memory), read once: their memory properties, whether a heap is counted, their
/// total size and the driver's raw `VK_EXT_memory_budget` `(budget, usage)` summed over them
/// (`None` without the extension).
pub(crate) struct CountedHeaps {
    pub(crate) mp: vk::PhysicalDeviceMemoryProperties,
    pub(crate) counted: Vec<bool>,
    pub(crate) total: u64,
    pub(crate) reading: Option<(u64, u64)>,
}

impl CountedHeaps {
    pub(crate) fn read(s: &VulkanShared) -> Self {
        let (mp, reading) = memory_reading(s);
        let uma = s.caps.unified_memory;
        let counted: Vec<bool> = mp.memory_heaps[..mp.memory_heap_count as usize]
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
        CountedHeaps {
            mp,
            counted,
            total,
            reading,
        }
    }

    /// Per memory type, by index, whether its heap is counted.
    pub(crate) fn counted_types(&self) -> Vec<bool> {
        self.mp.memory_types[..self.mp.memory_type_count as usize]
            .iter()
            .map(|t| self.counted[t.heap_index as usize])
            .collect()
    }
}

/// The counts `prof.vram` reads before and after a forward ([`VulkanShared::memory_counts`]).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct MemoryCounts {
    /// Live `VkDeviceMemory` objects.
    pub(crate) objects: u64,
    /// Blocks the pool has opened since it was made, live or not.
    pub(crate) opens: u64,
}

/// `run`'s result with `count()` read before and after it: how `prof.vram` brackets a forward.
pub(crate) fn vram_count_around<R, T>(
    count: impl Fn() -> T,
    run: impl FnOnce() -> R,
) -> (R, (T, T)) {
    let before = count();
    let out = run();
    (out, (before, count()))
}

/// The per-forward `prof.vram` line: forward `n` on `device`, with the live `VkDeviceMemory`
/// object count before and after it, the blocks the pool opened in between, and `empty_kept`, the
/// bytes of the device-local empty blocks the pool holds after it ([`pool::Pool::empty_bytes`]).
/// One fixed shape, so two builds' lines can be diffed.
pub(crate) fn vram_forward_line(
    n: u64,
    device: &str,
    (before, after): (MemoryCounts, MemoryCounts),
    empty_kept: u64,
) -> String {
    format!(
        "vram forward {n} on {device}: live memory objects {} -> {}, opened {}, empty kept \
         {:.1} MiB",
        before.objects,
        after.objects,
        after.opens - before.opens,
        empty_kept as f64 / (1u64 << 20) as f64
    )
}

/// One `prof.vram` sample after a forward's `Backend::execute` or `execute_chain` returns: both
/// wait for the forward's last submit to complete before returning, so the GPU work is done and
/// the driver's usage holds everything still allocated at that moment (the session's buffers,
/// pipelines and descriptor pools the forward built). Memory allocated and freed again within
/// the forward is gone by then and is not seen. Only raises the running maxima, which the
/// end-of-run line prints, and logs the forward's `vram forward` line ([`vram_forward_line`]) from
/// `counts`, the live memory object and block-open counts `(before, after)` around the forward
/// ([`vram_count_around`], which brackets only the backend's `execute` call).
/// Counted per call on this device: a multi-device backend calls each rank's `execute` once per
/// segment of its forward, so there `n` counts segments, not forwards.
pub(crate) fn vram_sample_forward(s: &VulkanShared, counts: (MemoryCounts, MemoryCounts)) {
    let n = s.vram_checkpoints.forwards.fetch_add(1, Ordering::Relaxed) + 1;
    tracing::info!(
        "{}",
        vram_forward_line(n, &s.caps.name, counts, s.pool.empty_bytes())
    );
    let usage = CountedHeaps::read(s).reading.map(|(_, usage)| usage);
    let tallied = s.device_used.load(Ordering::Relaxed);
    s.vram_checkpoints
        .peaks
        .lock()
        .unwrap()
        .note(usage, tallied, VramAt::Forward(n));
}

/// One `prof.vram` line at checkpoint `at`: the counted heaps ([`CountedHeaps`]), the driver's
/// budget and usage over them, and what this backend accounts for itself.
///
/// The point is the driver's own memory, which nothing in the backend tallies: `usage −
/// device_used`. `device_used` charges each `GpuOnly` allocation by its own size, a sub-allocation
/// in a pooled block included, never the block whole, so that difference also holds
/// everything on the counted heaps the tally leaves out: the free space of the open blocks, every
/// non-`GpuOnly` allocation (upload staging, readback), the unified-memory spill buffers (`GpuOnly`
/// but uncharged, `spilled`), `kv.overflow` host KV buffers on unified memory and P2P
/// (`Backing::External`) allocations. The open blocks and the bytes their chunks hold are printed
/// beside it so the largest of those can be told apart. `end` adds the running maxima over every
/// checkpoint and forward sample. With the pool's breakdown on, further lines break the live
/// memory down by memory type and allocation kind ([`vram_breakdown_lines`]).
pub(crate) fn vram_checkpoint(s: &VulkanShared, at: &'static str, end: bool) {
    const MIB: f64 = (1u64 << 20) as f64;
    let mib = |b: u64| b as f64 / MIB;
    let heaps = CountedHeaps::read(s);
    let tallied = s.device_used.load(Ordering::Relaxed);
    let counted_types = heaps.counted_types();
    let (blocks, chunks) = s.pool.open_blocks(|ty| counted_types[ty]);
    let blocks = format!(
        "open pool blocks {:.1} MiB, {:.1} MiB of them sub-allocated",
        mib(blocks),
        mib(chunks)
    );
    let act_live = s.act_live.load(Ordering::Relaxed);
    let act_peak = s.act_peak.load(Ordering::Relaxed);
    let act_held = s.act_held.load(Ordering::Relaxed);
    let objects = s.memory_objects();
    let mut peaks = s
        .vram_checkpoints
        .peaks
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    peaks.note(
        heaps.reading.map(|(_, usage)| usage),
        tallied,
        VramAt::Checkpoint(at),
    );
    let driver = match heaps.reading {
        None => "driver budget/usage unknown (no VK_EXT_memory_budget)".to_string(),
        Some((budget, usage)) => format!(
            "driver budget {:.1} MiB, usage {:.1} MiB; usage - device_used {:.1} MiB",
            mib(budget),
            mib(usage),
            (usage as i64 - tallied as i64) as f64 / MIB,
        ),
    };
    let peak = if end {
        let at_most = |p: Option<(u64, VramAt)>| match p {
            Some((v, seen)) => format!("{:.1} MiB at {seen}", mib(v)),
            None => "unknown".to_string(),
        };
        let untallied = match peaks.untallied {
            Some((v, seen)) => format!("{:.1} MiB at {seen}", v as f64 / MIB),
            None => "unknown".to_string(),
        };
        format!(
            "; over {} forward(s) and the checkpoints, highest usage {}, device_used {}, usage - \
             device_used {untallied}",
            s.vram_checkpoints.forwards.load(Ordering::Relaxed),
            at_most(peaks.usage),
            at_most(peaks.device_used),
        )
    } else {
        String::new()
    };
    drop(peaks);
    tracing::info!(
        "vram checkpoint '{at}' on {}: {} heap(s) {:.1} MiB; {driver}; device_used {:.1} MiB \
         (pooled sub-allocations by their own size); {blocks}; activations live {:.1} MiB, peak \
         {:.1} MiB, held for reuse {:.1} MiB (allocated, in device_used and the pool blocks); live \
         memory objects {objects}{peak}",
        s.caps.name,
        if s.caps.unified_memory {
            "unified"
        } else {
            "device-local"
        },
        mib(heaps.total),
        mib(tallied),
        mib(act_live),
        mib(act_peak),
        mib(act_held),
    );
    if let Some(breakdown) = s.pool.breakdown() {
        let types: Vec<(vk::MemoryPropertyFlags, usize)> = heaps.mp.memory_types
            [..heaps.mp.memory_type_count as usize]
            .iter()
            .map(|t| (t.property_flags, t.heap_index as usize))
            .collect();
        let usage = heaps.reading.map(|(_, usage)| usage);
        for line in vram_breakdown_lines(&breakdown, &types, &heaps.counted, usage) {
            tracing::info!("vram checkpoint '{at}' on {}: {line}", s.caps.name);
        }
    }
}

/// A memory type's property flags as the `prof.vram` breakdown prints them: the four that say
/// where the memory lives and how the host reaches it by name, any other bits raw.
fn mem_type_flags(flags: vk::MemoryPropertyFlags) -> String {
    use vk::MemoryPropertyFlags as F;
    let named = [
        (F::DEVICE_LOCAL, "DEVICE_LOCAL"),
        (F::HOST_VISIBLE, "HOST_VISIBLE"),
        (F::HOST_COHERENT, "HOST_COHERENT"),
        (F::HOST_CACHED, "HOST_CACHED"),
    ];
    let mut parts: Vec<String> = named
        .iter()
        .filter(|(f, _)| flags.contains(*f))
        .map(|(_, name)| name.to_string())
        .collect();
    let rest = named
        .iter()
        .fold(flags.as_raw(), |rest, (f, _)| rest & !f.as_raw());
    if rest != 0 {
        parts.push(format!("{rest:#x}"));
    }
    if parts.is_empty() {
        "no flags".to_string()
    } else {
        parts.join("|")
    }
}

/// Where a [`pool::MemKind`] sorts in a breakdown line, and what the line calls it.
fn mem_kind_order_and_name(kind: pool::MemKind) -> ((u8, u8), String) {
    use pool::MemKind as K;
    let loc = |l: Location| match l {
        Location::GpuOnly => 0,
        Location::CpuToGpu => 1,
        Location::GpuToCpu => 2,
    };
    match kind {
        K::Sub(l) => ((0, loc(l)), format!("{l:?}")),
        K::Own(l) => ((1, loc(l)), format!("{l:?} own blocks")),
        K::Mapped => ((2, 0), "mapped by the backend".to_string()),
        K::MappedSpill => ((3, 0), "mapped spill (uncharged)".to_string()),
        K::MappedStaging => ((4, 0), "mapped host staging (uncharged)".to_string()),
    }
}

/// The `prof.vram` breakdown of `b`'s live memory, as lines: one per memory type holding any,
/// with its flags and heap (`types`, by type index) and its bytes, which are its open shared
/// blocks whole plus every allocation with memory of its own; what the shared blocks hold is
/// listed inside them by location. Then the sum over the memory types on the `counted` heaps
/// beside the driver's `usage` of them, and the shared blocks and the tally's own blocks beside
/// the bytes of every block the heap itself holds.
pub(crate) fn vram_breakdown_lines(
    b: &pool::Breakdown,
    types: &[(vk::MemoryPropertyFlags, usize)],
    counted: &[bool],
    usage: Option<u64>,
) -> Vec<String> {
    const MIB: f64 = (1u64 << 20) as f64;
    let mib = |v: u64| format!("{:.1} MiB", v as f64 / MIB);
    let mut lines = Vec::new();
    let mut on_counted = 0u64;
    for (ty, &(flags, heap)) in types.iter().enumerate() {
        let mut kinds: Vec<_> = b
            .live
            .iter()
            .filter(|(t, _, bytes)| *t == ty && *bytes > 0)
            .map(|&(_, kind, bytes)| (mem_kind_order_and_name(kind), kind, bytes))
            .collect();
        kinds.sort_by_key(|(order, _, _)| order.0);
        let blocks = b.blocks.get(ty).copied().unwrap_or(0);
        if kinds.is_empty() && blocks == 0 {
            continue;
        }
        let (subs, owns): (Vec<_>, Vec<_>) = kinds
            .into_iter()
            .partition(|(_, kind, _)| matches!(kind, pool::MemKind::Sub(_)));
        let own: u64 = owns.iter().map(|(_, _, bytes)| bytes).sum();
        let held = subs
            .iter()
            .map(|((_, name), _, bytes)| format!("{name} {}", mib(*bytes)))
            .collect::<Vec<_>>();
        let held = if held.is_empty() {
            "nothing".to_string()
        } else {
            held.join(", ")
        };
        let mut parts = vec![format!("shared blocks {} holding {held}", mib(blocks))];
        parts.extend(
            owns.iter()
                .map(|((_, name), _, bytes)| format!("{name} {}", mib(*bytes))),
        );
        let total = blocks + own;
        let is_counted = counted.get(heap).copied().unwrap_or(false);
        let note = if is_counted { "" } else { ", not counted" };
        let head = format!(
            "memory type {ty} ({}; heap {heap}{note})",
            mem_type_flags(flags)
        );
        if is_counted {
            on_counted += total;
        }
        lines.push(format!("{head}: {} = {}", mib(total), parts.join(" + ")));
    }
    let shared: u64 = b.blocks.iter().sum();
    let own_blocks: u64 = b
        .live
        .iter()
        .filter(|(_, kind, _)| kind.own_block())
        .map(|(_, _, bytes)| bytes)
        .sum();
    let driver = match usage {
        Some(usage) => format!(
            "driver usage {}; usage - by type {:.1} MiB (the driver's own memory and anything \
             allocated outside the backend's allocators)",
            mib(usage),
            (usage as i64 - on_counted as i64) as f64 / MIB
        ),
        None => "driver usage unknown (no VK_EXT_memory_budget)".to_string(),
    };
    let ours = shared + own_blocks;
    let check = if ours == b.reserved {
        "agree".to_string()
    } else {
        format!("DISAGREE: the heap holds {}", mib(b.reserved))
    };
    lines.push(format!(
        "by memory type on the counted heaps {}; {driver}; the heap's blocks by type and tally {} \
         ({check} with the heap's own count)",
        mib(on_counted),
        mib(ours),
    ));
    lines
}

#[cfg_attr(feature = "profile", infr_prof::instrument)]
impl VulkanBackend {
    /// Create a `vk::Buffer` + pool allocation of the requested size/location.
    /// Device-local VRAM: total heap size and currently-available bytes. `available` comes from
    /// VK_EXT_memory_budget (live, accounts for other processes + our own allocations) when the
    /// extension is present, held at `budget_ceiling` where installed (the Mesa ANV
    /// unified-memory probe where the driver's free figure does not drop with our own
    /// allocations, and the Windows WDDM discrete device-local heap cap,
    /// `memory.wddm_budget_pct`, where idle `heapBudget` can contract under heavy allocation);
    /// otherwise it falls back to the total heap size (best effort).
    /// NOTE: the extension's `heapBudget` is a CEILING (how much this process may use in total),
    /// not free bytes — live free = `heapBudget - heapUsage`. Reporting the raw budget here once
    /// made `available` sit ~constant while we allocated GBs, which let the VRAM guard sail past
    /// a 53 GiB KV cache into VK_ERROR_DEVICE_LOST.
    ///
    /// The memory this backend holds that nothing uses (`VulkanShared::reclaimable`: the held
    /// activation buffers of `recycle.rs` and, with a live budget, the pool's empty device-local
    /// blocks) is added to `available`, as an estimate of the room it gives: an allocation that
    /// needs it gives it back first, but a block returns to the device only once all of it is
    /// free, so a held buffer sharing its block with a live one gives none, and one alone in its
    /// block gives the whole block (see `reclaimable`). It is carried as
    /// [`VramInfo::held`] as well, so [`VramInfo::alloc_room`] — the ceiling every sizing
    /// decision budgets against — leaves it out, exactly as the guard counts it. A reading
    /// changes nothing, so a poll (`infr serve`'s `/status`) does not cost the next forward its
    /// reuse. The guard reads `vram_info` without it, since it must see the device as it is, and
    /// the allocation that finds the room short gives it back and asks again.
    pub fn vram(&self) -> VramInfo {
        let held = self.shared.reclaimable();
        let mut v = vram_info(&self.shared, true);
        v.available = v.available.saturating_add(held).min(v.total);
        v.held = held;
        v
    }

    /// [`vram`](Self::vram) as the driver reports it, without the ceiling this backend holds the
    /// reading at where the driver's free figure does not drop with its own allocations: the
    /// figure a backend opened now would start from. For measuring what the device holds (a test
    /// building a `kernels.vulkan.vram_limit` on the memory in use reads it over time on one
    /// backend); every admission and sizing decision reads [`vram`](Self::vram). Hidden: only a
    /// test calls it.
    #[doc(hidden)]
    pub fn driver_vram(&self) -> VramInfo {
        vram_info(&self.shared, false)
    }

    /// Each heap's `(size, device-local, heapBudget, heapUsage)` as the driver reports it now,
    /// in heap order; budget and usage are `0` without `VK_EXT_memory_budget`. For a test that
    /// shows which heap a change in the room came from. Hidden: only a test calls it.
    #[doc(hidden)]
    pub fn heap_readings(&self) -> Vec<(u64, bool, u64, u64)> {
        heap_readings_from(&self.shared)
    }

    /// Bytes a new device-local allocation may still take before `check_vram_budget` REFUSES it:
    /// [`vram`](Self::vram)'s free figure minus the unused memory it reports as held
    /// ([`VramInfo::held`]) and the guard headroom the snapshot carries
    /// (`memory.guard_headroom_mib`). The live-device spelling of [`VramInfo::alloc_room`], which
    /// carries the full rationale.
    ///
    /// Sizing math must budget against this, not against `vram().available` — the guard enforces
    /// `used + want <= total - guard_headroom`, so the headroom at the bottom of "free" VRAM is
    /// reserved and can never be handed out. A context/placement decision that plans into it
    /// produces a session the allocator then refuses mid-prefill, which is the worst possible
    /// place to find out
    /// (observed on gemma-4-31B UD-Q5_K_XL: a clamped-but-exact 22610-token window died on a 2 MiB
    /// activation alloc at 23.86 GiB in use against a 23.73 GiB budget).
    ///
    /// Exact when the driver reports a live budget (VK_EXT_memory_budget, so `available` already
    /// nets out everything held); on the fallback path `available` is the whole heap, so this is
    /// the room only before this backend has allocated — which is when placement runs.
    pub fn alloc_room(&self) -> u64 {
        self.vram().alloc_room()
    }
}
