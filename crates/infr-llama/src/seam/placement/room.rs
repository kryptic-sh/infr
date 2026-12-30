//! The device's room as placement reads it: the settled VRAM reading, and what a fit holds back
//! or gets back beside it.

use super::*;

/// How long the first-load MoE placement re-reads the device's free VRAM before deciding to page or
/// refuse, and the interval between those reads. The reading is `heapBudget - heapUsage`, which
/// counts a process that has just exited until its driver releases the memory; a run started within
/// ~150 ms of one can see a stale figure and page every expert layer for its whole life, or be
/// refused outright on a smaller card (`docs/internals/disk-streaming.md` §3.8). The wait is
/// entered only when the first reading would page or refuse, so a healthy load never pays it.
#[cfg(not(target_os = "macos"))]
const VRAM_SETTLE_BOUND: std::time::Duration = std::time::Duration::from_millis(1000);

#[cfg(not(target_os = "macos"))]
pub const VRAM_SETTLE_STEP: std::time::Duration = std::time::Duration::from_millis(25);

/// The number of reads [`settle_vram_reading`] may make: the first one plus one per
/// [`VRAM_SETTLE_STEP`] inside [`VRAM_SETTLE_BOUND`]. Derived from the two so they cannot drift.
#[cfg(not(target_os = "macos"))]
pub fn vram_settle_reads() -> usize {
    (VRAM_SETTLE_BOUND.as_millis() / VRAM_SETTLE_STEP.as_millis()) as usize + 1
}

/// Re-read a short VRAM reading until the placement decision it implies improves, returning the
/// accepted reading and how many reads it took — or the last reading once [`VRAM_SETTLE_BOUND`]
/// (or [`vram_settle_reads`]) runs out. `improved` is the decision itself: the caller checks the
/// budget / rung it is about to decide on, so "improved" means the outcome, not a byte figure.
/// `sleep` is injected so a test can run the whole bound instantly; production passes
/// [`std::thread::sleep`] at [`VRAM_SETTLE_STEP`].
#[cfg(not(target_os = "macos"))]
pub fn settle_vram_reading(
    mut read: impl FnMut() -> infr_vulkan::VramInfo,
    mut improved: impl FnMut(&infr_vulkan::VramInfo) -> bool,
    mut sleep: impl FnMut(),
) -> (infr_vulkan::VramInfo, usize) {
    let started = std::time::Instant::now();
    let mut reads = 0usize;
    loop {
        let vram = read();
        reads += 1;
        // `reads` bounds a device whose reads take no time (and the tests' no-op sleeper); the
        // wall clock bounds one whose reads are slow.
        if improved(&vram) || reads >= vram_settle_reads() || started.elapsed() >= VRAM_SETTLE_BOUND
        {
            return (vram, reads);
        }
        sleep();
    }
}

/// Device memory a live session commits AFTER its KV cache is allocated, which therefore has to be
/// held back from [`reclamp_ctx_to_live_room`]'s budget: the compute pipelines, descriptor pools
/// and command buffers the driver builds while recording the first forwards. It is the driver's
/// own memory, so no `Backend` allocation accounts for it and only the live budget query sees it —
/// which is why it is a term here rather than a footprint somewhere.
///
/// Sized by measurement (7900 XTX, RADV): the gap between the driver's reported used bytes and
/// this backend's own tally grows from 187 MiB right after the weight load to 368 MiB at the peak
/// of a deep gemma-4-31B prefill — 181 MiB of pipeline/descriptor memory built during the run,
/// with the idle desktop's 43 MiB present in both figures and cancelling out. Rounded up to 256
/// MiB: the term protects the LAST thing to allocate, and under-reserving it lands as the
/// mid-prefill failure this whole path exists to prevent.
///
/// Deliberately NOT the same money as the allocator's guard headroom
/// (`memory.guard_headroom_mib`, `VramInfo::guard_headroom`). That headroom is the allocator's own
/// cushion below the free figure (alignment, block rounding); spending it on pipelines is what
/// left the guard nothing to cushion with and turned a 2 MiB overshoot into a failed request.
///
/// This is the generic default of `memory.post_kv_reserve_mib`, restated for the tests that price
/// a fit without a device: a live session reads the value its backend's snapshot carries
/// ([`VramInfo::post_kv_reserve`]) through [`DeviceMemory::post_kv_reserve`], which a device's
/// table row sizes from what its driver was measured to commit after the cache.
#[cfg(test)]
pub const POST_KV_DEVICE_RESERVE: u64 = 256 * 1024 * 1024;

/// [`DeviceMemory::alloc_room`] plus [`DeviceMemory::reclaimable`]: the room an allocation that
/// releases before it gives up (the guard's retry, the `kv.overflow` placement) can take, and the
/// one figure a difference of two room readings is taken over, so a release between them is not
/// read as memory the device freed.
pub fn room_with_reclaimable(memory: &dyn DeviceMemory) -> u64 {
    memory.alloc_room().saturating_add(memory.reclaimable())
}

/// The two readings a `kv.overflow` placement is priced from, [`DeviceMemory::alloc_room`] and
/// [`DeviceMemory::reclaimable`], taken after the backend has given back what it holds when the
/// cache can `spill`. A release returns what the device counts, not the estimate, so one taken
/// part-way through the placement would leave the price short of the room the placement decides
/// on; taken first, the placement has nothing left to release.
pub fn placement_room(memory: &dyn DeviceMemory, spill: bool) -> (u64, u64) {
    if spill {
        memory.release_reclaimable();
    }
    (memory.alloc_room(), memory.reclaimable())
}

/// The part of the weight upload's staging ring (`staging`, from
/// `infr_vulkan::VulkanBackend::weight_load_cost`) a fit holds back beside the post-KV reserve
/// (`reserve`, the snapshot's `memory.post_kv_reserve_mib`): what the ring exceeds the reserve by,
/// else nothing. The cold init ends the weight-load scope, which frees the ring, before the
/// re-clamp reads the room and before the KV cache, the activations or anything the reserve covers
/// is allocated, so the ring and those bytes are never held together: a load that leaves room for
/// the reserve beside the weights had room for the ring while it uploaded them. Every budget that
/// holds this back holds the reserve too, directly or inside [`kv_spill_reserve`].
#[cfg(any(test, not(target_os = "macos")))]
pub fn staging_past_reserve(staging: u64, reserve: u64) -> u64 {
    staging.saturating_sub(reserve)
}
