//! The policy for a KV cache that does not fit in VRAM.

use super::*;

/// On by default: place the KV cache VRAM-FIRST, spilling to system RAM only what does not fit.
/// Each per-layer/per-side KV buffer is tried in device-local VRAM; one that would leave less than
/// the session's spill reserve free ([`kv_stays_in_vram`]) is placed in host RAM instead and read
/// by attention over PCIe via its device address (the KV read seam is 100% `bufferDeviceAddress`,
/// so off-device bytes need no shader change). So a context whose KV overflows VRAM by a modest
/// amount keeps most layers resident and pays PCIe only on the spilled tail; a context that
/// overflows entirely spills entirely (slice-1 whole-host as the limiting case).
/// `INFR_KV_OVERFLOW=1` (config `kv.overflow`). Default ON (`INFR_KV_OVERFLOW=0` or empty = off =
/// VRAM-only); a cache that fits VRAM is placed exactly as without it, and the flag spills only
/// where [`kv_spill_armed`] allows. See [`VulkanBackend::alloc_kv_host`], [`kv_vram_bytes`], and
/// the ctx-clamp ladder's spill rung.
///
/// Read off the backend's `Config`, not the process environment; `budget::flag_from`'s grammar
/// (empty and `"0"` are OFF, unlike every `is_ok()` knob) is preserved by the config layer.
pub(crate) fn kv_overflow_enabled(cfg: &infr_core::config::Config) -> bool {
    cfg.kv.overflow
}

/// Whether `INFR_KV_OVERFLOW` (on by default) can spill on a device: the flag is on, the device is
/// not unified-memory, and the driver reports a live memory budget (`VK_EXT_memory_budget`).
///
/// - On a unified-memory device the system RAM a spilled buffer takes is counted in the same
///   budget as its device memory (`vram_info` sums every heap there), so a spill frees nothing.
/// - Without a live budget, the room the context ladder measures after the load
///   (`VramInfo::alloc_room`, the whole heap then) does not see what this backend has allocated,
///   while the allocation guard counts it: a cache the ladder judged to fit could leave the
///   activations nothing, and the spill's reserve could not be kept. Without the flag such a cache
///   is refused cleanly when it is allocated, so the spill stays off there.
///
/// Where it is not armed the flag places no KV buffer in system RAM and decides no context. The
/// one definition this backend's KV placement and, through `DeviceMemory::kv_spill_armed`, the
/// seam's context ladder read.
pub fn kv_spill_armed(overflow: bool, unified_memory: bool, live_budget: bool) -> bool {
    overflow && !unified_memory && live_budget
}

/// One-line startup warning when the user set `kv.overflow` (`INFR_KV_OVERFLOW`, `specified`) on a
/// discrete device whose driver does not report `VK_EXT_memory_budget`, so [`kv_spill_armed`] keeps
/// KV spill off. The flag is on by default, so a key the user never touched does not warn.
///
/// Returns `None` in every other combination (flag off or not set by the user, live budget
/// available, or unified memory where host RAM is already the same memory pool).
pub fn kv_overflow_no_budget_warning(
    overflow: bool,
    specified: bool,
    unified_memory: bool,
    live_budget: bool,
) -> Option<&'static str> {
    (overflow && specified && !unified_memory && !live_budget).then_some(
        "[infr] GPU: kv.overflow (INFR_KV_OVERFLOW) has no effect on this driver: \
         VK_EXT_memory_budget is unavailable, so live VRAM headroom cannot be measured and KV \
         spill stays off",
    )
}

/// Nouns for this backend's KV placement banner (see [`spill_report_line`], which owns the
/// skeleton every spill class shares). The spill clause is Vulkan-specific twice over: the host
/// bytes are ordinary host-visible memory (not page-locked) and attention reaches them
/// by DEVICE ADDRESS, which is the fact that makes off-device KV work at all here.
pub(crate) const KV_SPILL: SpillNouns<'static> = SpillNouns {
    env: "INFR_KV_OVERFLOW",
    noun: "KV buffers",
    resident_note: "no PCIe KV reads.",
    spill_note: "SYSTEM RAM — attention reads those K/V over PCIe by device address (PCIe-bound \
                 on the spilled layers). Spilled KV bytes are exempt from the VRAM budget guard.",
};

/// Diagnostic cap (in MiB) on CUMULATIVE KV bytes the VRAM-first spill will place in device-local
/// VRAM before spilling the rest to host: `INFR_KV_OVERFLOW_VRAM_MB`. Unset ⇒ no cap (spill only
/// when VRAM is genuinely full). `0` ⇒ nothing resident (whole-host, the slice-1 case). Its ONLY
/// purpose is to make the partial-spill mix and the whole-host case reproducible on models that
/// would otherwise fit entirely — for tests and apples-to-apples benchmarking. Gates KV placement
/// alone, never the real VRAM guard. Ignored when `INFR_KV_OVERFLOW` is off.
///
/// Carried on the `Config` in MiB (`kv.overflow_vram_mb`); the byte conversion is this accessor's.
///
/// KEEP (reviewed 2026-08-01; that report was folded into docs/backlog.md and deleted, so the
/// reasoning lives here rather than behind a citation). One read site, and a YAGNI sweep flagged it
/// as measurement scaffolding. It stays for the same reason as `debug.poison_uninit`: it costs
/// nothing when unset, and it is what makes a partial-spill placement reproducible on hardware
/// where the model would otherwise fit — i.e. what lets a placement bug be re-created on a machine
/// that is not the one that hit it. The feature it serves is opt-in either way.
pub fn kv_overflow_vram_cap(cfg: &infr_core::config::Config) -> Option<u64> {
    infr_core::budget::mib_bytes(cfg.kv.overflow_vram_mb)
}

/// `INFR_KV_OVERFLOW`'s placement rule for one KV buffer of `bytes`: it goes to device memory when
/// the diagnostic cap ([`kv_overflow_vram_cap`]) admits it beside the KV bytes `placed` there
/// already ([`SpillTally::admits`]), and, with `used` of the guard's `budget` taken, the
/// `committed` bytes it takes there (`Backend::kv_alloc_cost`) leave `reserve` free **and one more
/// buffer of that size free beyond it**; to system RAM otherwise.
///
/// The second buffer is the placement's granularity: a cache places whole buffers, so the last one
/// that fits takes the room right up to the line, and whatever the device commits past a buffer's
/// price (a host-mapped buffer's GPU page tables, a driver that rounds or re-budgets — docs/backlog.md
/// B13) comes out of the reserve instead. Holding one buffer of room past the reserve absorbs it;
/// the MX550's measured overshoot is recorded with its run in `docs/backlog.md`
/// (`B-MX550-VRAM-RESERVES`). A cache whose whole extent fits with one buffer to spare still
/// places every buffer.
///
/// The allocation decides each buffer with it against the live budget and this backend's tally;
/// [`kv_vram_bytes`] applies it to a whole cache before anything is allocated.
pub fn kv_stays_in_vram(
    used: u64,
    budget: u64,
    reserve: u64,
    committed: u64,
    placed: &SpillTally,
    cap: Option<u64>,
    bytes: u64,
) -> bool {
    let want = committed.saturating_mul(2).saturating_add(reserve);
    placed.admits(cap, bytes) && pool::fits_budget(used, want, budget)
}

/// The device-memory bytes, as committed, of a KV cache whose buffers ask for `bytes` and commit
/// `committed` each (`(bytes, committed)`, in the order they are allocated) that
/// `INFR_KV_OVERFLOW`'s placement keeps in device memory when `room` is free before the first,
/// `reserve` must stay free, one more buffer of a placed buffer's size must stay free past it
/// ([`kv_stays_in_vram`]) and `cap` bounds the KV bytes it places there
/// ([`kv_stays_in_vram`], buffer by buffer: one that does not fit goes to system RAM, and a
/// smaller one after it can still fit). The rest of the cache is what spills. The cap is counted
/// from this cache's first buffer, where the allocation counts it over the backend's life: a cache
/// allocated after another on the same backend has less of it left.
pub fn kv_vram_bytes(
    buffers: impl IntoIterator<Item = (u64, u64)>,
    room: u64,
    reserve: u64,
    cap: Option<u64>,
) -> u64 {
    let placed = SpillTally::default();
    buffers.into_iter().fold(0, |used, (bytes, c)| {
        if kv_stays_in_vram(used, room, reserve, c, &placed, cap, bytes) {
            placed.record_vram(bytes);
            used + c
        } else {
            used
        }
    })
}

#[cfg_attr(feature = "profile", infr_prof::instrument)]
impl VulkanBackend {
    /// [`kv_spill_armed`] for this backend: its `kv.overflow`, whether it is unified-memory, and
    /// whether its driver reports a live budget.
    pub(crate) fn spill_armed(&self) -> bool {
        kv_spill_armed(
            kv_overflow_enabled(&self.cfg),
            self.shared.caps.unified_memory,
            self.shared.has_mem_budget,
        )
    }

    /// Where `kv.overflow`'s VRAM-first placement has put this backend's KV buffers so far: how
    /// many, and how many bytes, in device memory and in system RAM. All zero with the flag off.
    pub fn kv_spill_counts(&self) -> infr_core::budget::SpillCounts {
        self.shared.kv_spill.counts()
    }

    /// Whether `INFR_KV_OVERFLOW`'s VRAM-first placement keeps a KV buffer of `bytes` in device
    /// memory: [`kv_stays_in_vram`] over the used/budget figures
    /// [`check_vram_budget`](Self::check_vram_budget) reads, this backend's KV tally and cap, the
    /// buffer priced at what `Backend::kv_alloc_cost` says the device commits for it, and the
    /// session's spill reserve held free (with one buffer of room past it, the placement's
    /// granularity). It prices the buffer at that commitment where the guard
    /// checks the driver's `requirements.size` for it, and it ignores `INFR_NO_VRAM_GUARD` and the
    /// sub-MiB skip — a placement decision, not a safety gate — so a `true` with a zero reserve is
    /// the guard's admission only as far as the two sizes agree (B13: the driver can take a few KB
    /// more), and a VRAM allocation the guard then refuses goes to system RAM instead.
    ///
    /// Memory the backend holds that nothing uses ([`VulkanShared::reclaimable`]: held activation
    /// buffers, empty pool blocks) is counted as used by that reading, so a buffer it would push
    /// to system RAM is tested again with it counted as room; when that fits, it is given back
    /// ([`VulkanShared::release_recycled`]) and the decision is made on what the device then
    /// reports, as the unified-memory spill decides (`make_buf_ex_once`).
    pub(crate) fn kv_stays_in_vram(&self, bytes: u64) -> bool {
        let committed = self.shared.kv_alloc_cost().0.committed(bytes);
        let reserve = self.shared.kv_spill_reserve.load(Ordering::Relaxed);
        let cap = kv_overflow_vram_cap(&self.cfg);
        let stays = |reclaimed: u64| {
            let (_, used, budget) = self.budget_snapshot();
            kv_stays_in_vram(
                used.saturating_sub(reclaimed),
                budget,
                reserve,
                committed,
                &self.shared.kv_spill,
                cap,
                bytes,
            )
        };
        stays(0) || (stays(self.shared.reclaimable()) && self.release_recycled() > 0 && stays(0))
    }
}
