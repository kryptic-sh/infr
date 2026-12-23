//! Waiting for the driver's budget to show freed memory.

use super::*;

/// Raw live driver availability (`budget - usage`) on counted heaps with neither the backend's
/// budget ceiling (`apply_ceiling = false`) nor `max_vram` (`None`) applied.
///
/// Both clamps must stay off here: a tight `INFR_MAX_VRAM` saturating `available` at `0` would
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
