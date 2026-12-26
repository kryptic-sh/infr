//! Waiting for the driver's budget to show freed memory.

use super::*;
use std::time::{Duration, Instant};

/// Raw live driver availability (`budget - usage`) on counted heaps with neither the backend's
/// budget ceiling (`apply_ceiling = false`) nor `max_vram` (`None`) applied.
///
/// Both clamps must stay off here: a tight `INFR_MAX_VRAM` saturating `available` at `0` would
/// hide a post-free reclaim, and on Mesa ANV (`BudgetCeiling::AnvTracked`), raw `heapBudget` sits
/// above `ceiling` while the staging ring is live — clamping `before` down to `ceiling` makes the
/// transient `-128 MiB` dip on `drop(ring)` look like an immediate fake rise equal to
/// `raw_budget - ceiling`, exiting [`wait_for_reclaim`] before `i915` reclaims the freed pages.
pub fn uncapped_vram_avail(s: &VulkanShared) -> u64 {
    vram_info_with_limit(s, false, None).available
}

/// Polling cadence and cap for [`wait_for_reclaim`]: 2 ms per step, 100 ms cap.
pub const RECLAIM_POLL_INTERVAL: std::time::Duration = std::time::Duration::from_millis(2);

pub const RECLAIM_POLL_MAX_STEPS: usize = 50;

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
///
/// Known issue: docs/known-issues.md, "ANV's free memory figure comes back late after a free".
///
/// Known issue: docs/known-issues.md, "RADV's memory usage figure lags a process's own frees".
pub fn wait_for_reclaim(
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

/// The longest `VulkanShared::release_reclaimable` waits for the driver's reading to show what
/// it freed.
pub const RELEASE_SETTLE: Duration = Duration::from_millis(250);

/// How often `VulkanShared::release_reclaimable` reads the driver's budget while it waits.
pub const RELEASE_POLL: Duration = Duration::from_millis(1);

/// A heap's `(size, device-local, heapBudget, heapUsage)`, as [`crate::heap_readings_from`] reads
/// it.
type HeapReading = (u64, bool, u64, u64);

/// `heapBudget` less `heapUsage`, summed over the heaps the allocation guard counts
/// ([`crate::heap_counted`]), signed and unclamped. The guard's own free figure clamps each heap
/// at 0 and at the heap's size and saturates at `max_vram`, so on an oversubscribed heap or
/// under a limit it does not rise by what a release freed; this difference does, and it is over
/// the guard's heap set so that, on unified memory, a heap losing budget as another loses usage
/// shows as no rise.
fn guard_headroom(readings: &[HeapReading], uma: bool) -> i128 {
    readings
        .iter()
        .filter(|&&(_, device_local, _, _)| crate::heap_counted(uma, device_local))
        .map(|&(_, _, budget, usage)| i128::from(budget) - i128::from(usage))
        .sum()
}

/// Whether a settle has done: the headroom reached `target` (or passed it), or `waited` reached
/// `cap`, after which the decision is taken on what is read.
fn settled(headroom: i128, target: i128, waited: Duration, cap: Duration) -> bool {
    headroom >= target || waited >= cap
}

/// Poll `read` every `poll` until the guard's headroom over its readings has risen by at least
/// `gone` from `before`, or `cap` has passed. A rise past `gone` ends it at once: a driver can
/// move several heaps for one block. Returns whether the rise was seen.
pub fn wait_for_rise(
    uma: bool,
    before: &[HeapReading],
    gone: u64,
    mut read: impl FnMut() -> Vec<HeapReading>,
    cap: Duration,
    poll: Duration,
) -> bool {
    let target = guard_headroom(before, uma).saturating_add(i128::from(gone));
    let started = Instant::now();
    loop {
        let headroom = guard_headroom(&read(), uma);
        if settled(headroom, target, started.elapsed(), cap) {
            return headroom >= target;
        }
        std::thread::sleep(poll);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const MIB: u64 = 1 << 20;
    const POLL: Duration = Duration::from_millis(1);
    const WAIT_MAX: Duration = Duration::from_millis(40);

    /// A two-heap part's heaps: host (heap 0) and device-local (heap 1), with the host heap's
    /// budget and the device-local heap's usage as given.
    fn two_heaps(host_budget: u64, dl_usage: u64) -> Vec<HeapReading> {
        vec![
            (10_000 * MIB, false, host_budget, 500 * MIB),
            (20_000 * MIB, true, 19_000 * MIB, dl_usage),
        ]
    }

    /// Plays `seq` as the successive readings, repeating the last.
    fn playing(seq: Vec<Vec<HeapReading>>) -> impl FnMut() -> Vec<HeapReading> {
        let mut i = 0;
        move || {
            let r = seq[i.min(seq.len() - 1)].clone();
            i += 1;
            r
        }
    }

    #[test]
    fn a_settle_keeps_waiting_while_the_guards_sum_has_not_moved() {
        let gone = 33 * MIB;
        let before = two_heaps(9_000 * MIB, 600 * MIB);
        // The host heap loses budget as the device-local heap loses usage: the device-local
        // reading rises at once and the guard's sum does not.
        let lagging = two_heaps(9_000 * MIB - 37 * MIB, 600 * MIB - gone);
        let caught_up = two_heaps(9_000 * MIB, 600 * MIB - gone);
        let started = Instant::now();
        assert!(
            !wait_for_rise(
                true,
                &before,
                gone,
                playing(vec![lagging.clone()]),
                WAIT_MAX,
                POLL
            ),
            "a device-local rise the host heap's budget loss cancels is not the release"
        );
        assert!(started.elapsed() >= WAIT_MAX, "it waited out its cap");
        assert!(
            wait_for_rise(
                true,
                &before,
                gone,
                playing(vec![lagging, caught_up]),
                WAIT_MAX,
                POLL
            ),
            "a rise of the destroyed bytes ends the wait"
        );
    }

    #[test]
    fn a_discrete_card_waits_on_its_device_local_heaps_alone() {
        let gone = 33 * MIB;
        let before = two_heaps(9_000 * MIB, 600 * MIB);
        // The host heap's budget loss is not the guard's business on a discrete card.
        let after = two_heaps(9_000 * MIB - 37 * MIB, 600 * MIB - gone);
        assert!(wait_for_rise(
            false,
            &before,
            gone,
            playing(vec![after]),
            WAIT_MAX,
            POLL
        ));
    }

    #[test]
    fn an_oversubscribed_heap_still_shows_the_release() {
        let gone = 33 * MIB;
        // Usage past budget: the guard's clamped free figure reads 0 before and after.
        let before = vec![(10_000 * MIB, true, 9_000 * MIB, 9_500 * MIB)];
        let after = vec![(10_000 * MIB, true, 9_000 * MIB, 9_500 * MIB - gone)];
        assert!(wait_for_rise(
            true,
            &before,
            gone,
            playing(vec![after]),
            WAIT_MAX,
            POLL
        ));
    }

    #[test]
    fn a_rise_past_the_destroyed_bytes_ends_the_settle_at_once() {
        let before = two_heaps(9_000 * MIB, 600 * MIB);
        let after = two_heaps(9_000 * MIB, 600 * MIB - 3 * 33 * MIB);
        let started = Instant::now();
        assert!(wait_for_rise(
            true,
            &before,
            33 * MIB,
            playing(vec![after]),
            WAIT_MAX,
            POLL
        ));
        assert!(started.elapsed() < WAIT_MAX);
    }

    #[test]
    fn the_settle_ends_at_its_cap_whatever_the_figure_reads() {
        assert!(!settled(0, 1, WAIT_MAX - POLL, WAIT_MAX));
        assert!(settled(0, 1, WAIT_MAX, WAIT_MAX));
        assert!(settled(1, 1, Duration::ZERO, WAIT_MAX));
    }

    #[test]
    fn a_target_that_includes_the_host_bytes_is_not_met_by_a_host_only_rise() {
        let before = two_heaps(9_000 * MIB, 600 * MIB);
        // The release destroyed 20 MiB of device-local blocks and 10 MiB of host ones. The
        // host heap's headroom has risen by more than its blocks (its budget came back) while
        // the device-local heap has not moved: the device-local bytes alone would call that
        // settled.
        let host_back = two_heaps(9_000 * MIB + 25 * MIB, 600 * MIB);
        assert!(wait_for_rise(
            true,
            &before,
            20 * MIB,
            playing(vec![host_back.clone()]),
            WAIT_MAX,
            POLL
        ));
        assert!(!wait_for_rise(
            true,
            &before,
            30 * MIB,
            playing(vec![host_back]),
            WAIT_MAX,
            POLL
        ));
    }
}
