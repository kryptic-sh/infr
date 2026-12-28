//! `VramInfo`, the budget readings and ceilings, and the VRAM checkpoints.

use super::*;

mod ceiling;
mod checkpoint;
mod heaps;
mod reclaim;

pub use ceiling::*;
pub use checkpoint::*;
pub use heaps::*;
pub use reclaim::*;

/// The budget reading behind [`VulkanBackend::vram`], for a reader that must not wait for whoever
/// holds the backend. It holds copies of values that are fixed once the backend is built, and
/// nothing of the backend or its device, so it reads the same after they are gone.
///
/// It cannot see the backend's pool, so its `held` is zero and its `available` leaves out the
/// empty blocks that [`VulkanBackend::vram`] adds.
#[derive(Clone)]
pub struct VramProbe {
    source: BudgetSource,
    ceiling: Option<BudgetCeiling>,
    max_vram: Option<SizeSpec>,
}

impl VramProbe {
    /// The device's memory as it is now.
    pub fn read(&self) -> VramInfo {
        self.source
            .snapshot(true, self.ceiling.as_ref(), self.max_vram)
    }
}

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
    /// The device's own `total` when `kernels.vulkan.max_vram` (`INFR_MAX_VRAM`) capped this
    /// snapshot below it; `None` when nothing was capped. [`VramInfo::limit_note`] labels the
    /// figures where this crate prints them (the allocation guard's refusal, the `prof.vram`
    /// post-load line) and where `infr-llama` prints them (the `ctx clamp` warning and the "no
    /// usable KV cache fits" refusal); the startup log, `infr devices`, `infr tune show` and
    /// `infr serve`'s `/status` report the configured limit and the device's real total directly.
    pub limited_from: Option<u64>,
    /// The configured `kernels.vulkan.max_vram` (`INFR_MAX_VRAM`) resolved to bytes against
    /// the device's real total whenever a limit is set, even if it is at or above that total and
    /// therefore did not cap `total`; `None` when no limit is configured.
    pub configured_limit: Option<u64>,
    /// Device memory this backend holds that nothing uses, which [`available`](Self::available)
    /// counts as room but the allocation guard counts as in use: on a device that reports a live
    /// budget, the pool's empty device-local blocks (each memory type's last block, and those
    /// `memory.retain_mib` keeps). They are still allocated; the guard gives them back only when
    /// an allocation needs them (empty blocks are destroyed whole). [`alloc_room`] therefore
    /// leaves them out — a plan that counted them as room plans memory the guard refuses — and
    /// the `INFR_KV_OVERFLOW` placement and the unified-memory spill give them back before they
    /// send a buffer off the device for want of it. Zero until the backend has allocated
    /// something. [`VulkanBackend::vram`] sets it; a snapshot built without one carries zero.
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
    /// The device's real total memory in bytes, before any `kernels.vulkan.max_vram` cap.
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
    pub(crate) fn capped(self, limit: Option<SizeSpec>) -> Self {
        let Some(spec) = limit else {
            return Self {
                configured_limit: None,
                ..self
            };
        };
        let configured = spec.resolve(self.total);
        if configured >= self.total {
            return Self {
                configured_limit: Some(configured),
                ..self
            };
        }
        let used = self.total.saturating_sub(self.available);
        Self {
            total: configured,
            available: configured.saturating_sub(used),
            limited_from: Some(self.total),
            configured_limit: Some(configured),
            ..self
        }
    }

    /// `" (limited from <device total> by INFR_MAX_VRAM)"` when this snapshot was capped, else
    /// empty: the label a message printing this snapshot's figures appends to them.
    pub fn limit_note(&self) -> String {
        match self.limited_from {
            Some(real) => format!(" (limited from {} by INFR_MAX_VRAM)", fmt_bytes(real)),
            None => String::new(),
        }
    }
}

/// Refuse a `kernels.vulkan.max_vram` of zero bytes, from any layer (the environment layer
/// already refuses it with its own message): a limit of nothing is never meant, and it would turn
/// every allocation into a refusal rather than switching the limit off.
pub fn check_max_vram(limit: Option<SizeSpec>) -> Result<()> {
    match limit {
        Some(SizeSpec::Bytes(0)) => Err(be(
            "kernels.vulkan.max_vram is 0 bytes: a limit must leave the device some memory \
             (unset it to run without one)"
                .to_string(),
        )),
        _ => Ok(()),
    }
}

/// The bytes `limit` (`kernels.vulkan.max_vram`, a percentage of `total`) leaves a device whose
/// guard counts `total` bytes: `None` when there is no limit or it is at or above `total`, where it
/// changes nothing. A limit never raises a figure.
pub fn vram_cap(limit: Option<SizeSpec>, total: u64) -> Option<u64> {
    let cap = limit?.resolve(total);
    (cap < total).then_some(cap)
}

/// Human byte count for the budget guard's error, in the LARGEST unit that keeps a significant
/// digit. A fixed `{:.2} GiB` printed "0.00 GiB requested" for anything under ~5 MiB — a guard
/// error that reads as nonsense exactly when it fires on a small allocation (the last straw on a
/// budget the big tensors already filled).
pub fn fmt_bytes(b: u64) -> String {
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
    /// The memory this backend holds that nothing uses (`VulkanShared::reclaimable`: with a live
    /// budget, the pool's empty device-local blocks) is added to `available`, as an estimate of
    /// the room it gives: an allocation that needs it gives it back first, but a block returns to
    /// the device only once all of it is free (see `reclaimable`). It is carried as
    /// [`VramInfo::held`] as well, so [`VramInfo::alloc_room`] — the ceiling every sizing
    /// decision budgets against — leaves it out, exactly as the guard counts it. A reading
    /// changes nothing, so a poll (`infr serve`'s `/status`) does not trim the pool. The guard
    /// reads `vram_info` without it, since it must see the device as it is, and the allocation
    /// that finds the room short gives it back and asks again.
    pub fn vram(&self) -> VramInfo {
        let held = self.shared.reclaimable();
        let mut v = vram_info(&self.shared, true);
        v.available = v.available.saturating_add(held).min(v.total);
        v.held = held;
        v
    }

    /// A [`VramProbe`] of this backend.
    pub fn vram_probe(&self) -> VramProbe {
        VramProbe {
            source: BudgetSource::of(&self.shared),
            ceiling: self.shared.budget_ceiling.get().cloned().flatten(),
            max_vram: self.shared.max_vram,
        }
    }

    /// [`vram`](Self::vram) as the driver reports it, without the ceiling this backend holds the
    /// reading at where the driver's free figure does not drop with its own allocations: the
    /// figure a backend opened now would start from. For measuring what the device holds (a test
    /// building a `kernels.vulkan.max_vram` on the memory in use reads it over time on one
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
