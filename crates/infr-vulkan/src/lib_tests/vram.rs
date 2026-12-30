//! The VRAM budget, its limit and its ceilings.

use super::*;

/// `kernels.vulkan.vram_guard` (`INFR_VRAM_GUARD`).
/// Off, it turns the alloc-time budget check into a no-op; on, an ask several times the
/// device's capacity is refused. Drives `check_vram_budget` directly, so it asserts the guard
/// itself and allocates nothing.
#[test]
#[ignore = "requires a Vulkan-capable GPU"]
fn clearing_vram_guard_disables_the_budget_check() {
    let build = |guard: bool| {
        let mut cfg = test_config();
        cfg.kernels.vulkan.vram_guard = guard;
        VulkanBackend::new_with(Arc::new(cfg)).expect("VulkanBackend::new_with")
    };
    let guarded = build(true);
    let huge = guarded.vram().total.saturating_mul(4);
    assert!(
        guarded.check_vram_budget(huge).is_err(),
        "the guard must refuse {huge} bytes on a device with {} total",
        guarded.vram().total
    );
    // The sub-MiB skip is unconditional and unchanged.
    assert!(guarded.check_vram_budget(1024).is_ok());
    drop(guarded);

    let unguarded = build(false);
    assert!(
        unguarded.check_vram_budget(huge).is_ok(),
        "`vram_guard = false` must make the check a no-op"
    );
}

/// `kernels.vulkan.max_vram` as a snapshot sees it: below the device's figure it becomes the
/// total, the bytes in use stay what they were, and the free figure shrinks by what the limit
/// took (to nothing when the limit is below what is in use); a percentage is of the device's
/// figure; at or above that figure, `total`, `available` and `limited_from` are unchanged while
/// `configured_limit` records the resolved limit; unset leaves `configured_limit` as `None`.
/// Pure, so no GPU.
#[test]
fn max_vram_caps_a_snapshot_and_never_raises_it() {
    const GIB: u64 = 1 << 30;
    let snap = VramInfo {
        total: 24 * GIB,
        available: 20 * GIB,
        live: true,
        uma: false,
        ..VramInfo::default()
    };
    let capped = |limit: SizeSpec| snap.capped(Some(limit));

    let six = capped(SizeSpec::Bytes(6 * GIB));
    assert_eq!(
        (
            six.total,
            six.available,
            six.limited_from,
            six.configured_limit
        ),
        (6 * GIB, 2 * GIB, Some(24 * GIB), Some(6 * GIB)),
        "the 4 GiB in use stay in use under the limit"
    );
    assert_eq!(six.device_total(), 24 * GIB);
    assert_eq!(
        six.alloc_room(),
        2 * GIB - VramInfo::default().guard_headroom
    );
    assert_eq!((six.live, six.uma), (snap.live, snap.uma));

    let half = capped(SizeSpec::Percent(0.5));
    assert_eq!(
        (
            half.total,
            half.available,
            half.limited_from,
            half.configured_limit,
            half.device_total()
        ),
        (12 * GIB, 8 * GIB, Some(24 * GIB), Some(12 * GIB), 24 * GIB)
    );

    let under_use = capped(SizeSpec::Bytes(3 * GIB));
    assert_eq!(
        (
            under_use.total,
            under_use.available,
            under_use.limited_from,
            under_use.configured_limit,
            under_use.device_total()
        ),
        (3 * GIB, 0, Some(24 * GIB), Some(3 * GIB), 24 * GIB)
    );

    let unset = snap.capped(None);
    assert_eq!(
        (
            unset.total,
            unset.available,
            unset.limited_from,
            unset.configured_limit,
            unset.device_total()
        ),
        (snap.total, snap.available, None, None, snap.total),
        "None must leave the snapshot unlimited"
    );

    for (spec, expected_configured) in [
        (SizeSpec::Bytes(24 * GIB), 24 * GIB),
        (SizeSpec::Bytes(64 * GIB), 64 * GIB),
        (SizeSpec::Percent(1.5), 36 * GIB),
    ] {
        let same = snap.capped(Some(spec));
        assert_eq!(
            (
                same.total,
                same.available,
                same.limited_from,
                same.configured_limit,
                same.device_total()
            ),
            (
                snap.total,
                snap.available,
                None,
                Some(expected_configured),
                snap.total
            ),
            "{spec:?} must not cap total/available but must record configured_limit"
        );
    }
}

/// A zero-byte limit is refused before any device work; every other spelling is accepted.
#[test]
fn a_zero_max_vram_is_refused() {
    let err = check_max_vram(Some(SizeSpec::Bytes(0))).expect_err("a 0-byte limit");
    assert!(err.to_string().contains("max_vram is 0 bytes"), "{err}");
    for ok in [None, Some(SizeSpec::Bytes(1)), Some(SizeSpec::Percent(0.5))] {
        assert!(check_max_vram(ok).is_ok(), "{ok:?}");
    }
}

/// On real hardware: `kernels.vulkan.max_vram` reaches the figures every budget reads and the
/// guard that enforces them. A limit leaving the guard 1 GiB above what is in use refuses an
/// allocation of that size, with an error naming the device's own figure, where the same
/// device without the limit lets it through; a limit above the device's memory changes
/// nothing. Drives `check_vram_budget` and an `alloc` the guard refuses, so it commits nothing.
#[test]
#[ignore = "requires a Vulkan-capable GPU"]
fn config_max_vram_caps_the_budget_and_the_guard() {
    const GIB: u64 = 1 << 30;
    let build = |limit: Option<SizeSpec>| {
        let mut cfg = test_config();
        cfg.kernels.vulkan.max_vram = limit;
        VulkanBackend::new_with(Arc::new(cfg)).expect("VulkanBackend::new_with")
    };
    let free = build(None);
    let real = free.vram();
    assert_eq!(real.limited_from, None);
    // The limit applies to the driver's own reading. On a Windows discrete card `vram()` also counts
    // the space above the `memory.wddm_budget_pct` ceiling as used.
    let driver = free.driver_vram();
    let used = driver.total - driver.available;
    assert!(
        free.check_vram_budget(GIB).is_ok(),
        "the device must have 1 GiB to spare for this test: {real:?}"
    );
    drop(free);

    let limit = used + GIB;
    let limited = build(Some(SizeSpec::Bytes(limit)));
    let v = limited.vram();
    assert_eq!((v.total, v.limited_from), (limit, Some(real.total)));
    assert!(
        limited.alloc_room() < GIB,
        "the fit's ceiling under the limit: {}",
        limited.alloc_room()
    );
    let refused = limited
        .check_vram_budget(GIB)
        .expect_err("the guard must refuse what the limit forbids");
    assert!(
        refused.to_string().contains("limited from"),
        "the refusal must say the budget is limited: {refused}"
    );
    assert!(
        limited
            .alloc(GIB as usize, BufferUsage::Activations)
            .is_err()
    );
    drop(limited);

    let above = build(Some(SizeSpec::Bytes(real.total.saturating_mul(2))));
    let v = above.vram();
    assert_eq!((v.total, v.limited_from), (real.total, None));
    assert!(above.check_vram_budget(GIB).is_ok());
}

/// `wait_for_reclaim` returns immediately with zero sleeps when availability rises right away,
/// polls until at least 15/16 of the freed bytes appear when kernel BO reclaim is delayed (not
/// exiting early at 3/4, which leaves 1 of 4 ring slots unreclaimed), is a no-op for zero freed
/// bytes, and stops at `RECLAIM_POLL_MAX_STEPS` without hanging if the memory never returns.
#[test]
fn wait_for_reclaim_handles_immediate_delayed_zero_and_timeout() {
    let before: u64 = 1000 << 20;
    let ring: u64 = 128 << 20;
    let three_quarters: u64 = ring * 3 / 4; // 96 MiB (3 of 4 slots)
    let target: u64 = ring * 15 / 16; // 120 MiB

    // 1. Immediate reclaim: 0 sleeps, 1 read.
    let (mut reads, mut sleeps) = (0usize, 0usize);
    wait_for_reclaim(
        before,
        ring,
        || {
            reads += 1;
            before + ring
        },
        |_| sleeps += 1,
    );
    assert_eq!((reads, sleeps), (1, 0), "immediate reclaim must not sleep");

    // 2. Delayed reclaim: does not exit early at 3/4 (96 MiB), stops as soon as delta >= 15/16.
    let sequence = [
        before,                  // +0 ms: dip still hides freed bytes
        before + three_quarters, // +2 ms: 3 of 4 slots (96 MiB) -> must keep polling
        before + target - 1,     // +4 ms: still 1 byte short of 15/16
        before + target,         // +6 ms: hits 15/16 threshold (120 MiB) -> stop
        before + ring,           // must not be read
    ];
    let (mut idx, mut slept) = (0usize, Vec::new());
    wait_for_reclaim(
        before,
        ring,
        || {
            let v = sequence[idx];
            idx += 1;
            v
        },
        |d| slept.push(d),
    );
    assert_eq!(idx, 4, "must stop on the first reading >= 15/16");
    assert_eq!(slept, vec![RECLAIM_POLL_INTERVAL; 3]);

    // 3. Zero counted bytes: no reads, no sleeps.
    let (mut reads, mut sleeps) = (0usize, 0usize);
    wait_for_reclaim(
        before,
        0,
        || {
            reads += 1;
            before
        },
        |_| sleeps += 1,
    );
    assert_eq!((reads, sleeps), (0, 0), "zero bytes is a no-op");

    // 4. Timeout cap: stops at RECLAIM_POLL_MAX_STEPS sleeps without hanging.
    let (mut reads, mut sleeps) = (0usize, 0usize);
    wait_for_reclaim(
        before,
        ring,
        || {
            reads += 1;
            before
        },
        |_| sleeps += 1,
    );
    assert_eq!(sleeps, RECLAIM_POLL_MAX_STEPS);
    assert_eq!(reads, RECLAIM_POLL_MAX_STEPS + 1);
}

/// Windows WDDM discrete heap ceilings cap device-local heaps at the given percentage (85, the
/// default, here) of their physical size, leave host heaps uncapped at `u64::MAX`, and
/// compose with `heap_free` so both a lower live budget and the 85% ceiling are honored.
#[test]
fn wddm_discrete_heap_ceilings_cap_device_local_heaps_at_the_given_percent() {
    let vram_24g: u64 = 24 << 30;
    let host_64g: u64 = 64 << 30;
    let ceilings = wddm_discrete_heap_ceilings(&[(host_64g, false), (vram_24g, true)], 85);
    let expected_cap = (vram_24g as u128 * 17 / 20) as u64;
    assert_eq!(ceilings, vec![u64::MAX, expected_cap]);

    // Idle WDDM reading (~97% budget, 0.5 GiB usage) is held at the 85% ceiling.
    let idle_budget = (vram_24g as u128 * 97 / 100) as u64;
    let idle_usage = 512 << 20;
    assert_eq!(
        heap_free(idle_budget, idle_usage, vram_24g, Some(ceilings[1])),
        expected_cap - idle_usage,
        "idle 97% WDDM budget must be capped at 85%"
    );

    // A live budget that has already contracted below 85% (e.g. another app holding VRAM) is
    // still honored verbatim.
    let low_budget = (vram_24g as u128 * 75 / 100) as u64;
    let usage = 16 << 30;
    assert_eq!(
        heap_free(low_budget, usage, vram_24g, Some(ceilings[1])),
        low_budget - usage,
        "a live budget below the 85% ceiling must win over the ceiling"
    );

    // Host heap ceiling is `u64::MAX`, so its live budget is passed through untouched.
    let host_budget = 40 << 30;
    let host_usage = 8 << 30;
    assert_eq!(
        heap_free(host_budget, host_usage, host_64g, Some(ceilings[0])),
        host_budget - host_usage,
        "host heaps stay uncapped"
    );

    // Composing `WddmPhysical` with `INFR_MAX_VRAM` (`VramInfo::capped`):
    // - A small limit (4 GiB on a 24 GiB card with 0.5 GiB used and 24 GiB idle budget) sees
    //   real driver usage (~3.5 GiB available), NOT 0 from subtracting the 15% WDDM headroom.
    // - A large limit (22 GiB) is still clamped to the 85% WDDM physical ceiling (~19.9 GiB).
    let wddm = BudgetCeiling::WddmPhysical(ceilings);
    let heaps_idle = [
        HeapSnapshot {
            size: host_64g,
            device_local: false,
            reading: Some((host_budget, host_usage)),
        },
        HeapSnapshot {
            size: vram_24g,
            device_local: true,
            reading: Some((vram_24g, idle_usage)),
        },
    ];
    let small = vram_info_from(
        &heaps_idle,
        true,
        false,
        true,
        Some(&wddm),
        Some(SizeSpec::Bytes(4 << 30)),
    );
    assert_eq!(
        small.available,
        (4 << 30) - idle_usage,
        "a 4 GiB max_vram on a 24 GiB WDDM card must leave ~3.5 GiB, not 0"
    );
    let large = vram_info_from(
        &heaps_idle,
        true,
        false,
        true,
        Some(&wddm),
        Some(SizeSpec::Bytes(22 << 30)),
    );
    assert_eq!(
        large.available,
        expected_cap - idle_usage,
        "a 22 GiB max_vram on a 24 GiB WDDM card must still be capped at the 85% WDDM ceiling"
    );
}

/// The hard allocation guard and the VRAM-first KV placement decide against ONE budget. Every
/// shape of reading the backend can take — a live driver figure, no live budget (its own
/// tally), ANV's budget that grows with unwritten allocations, WDDM's idle `heapBudget` below
/// the heap — with a non-default `memory.guard_headroom_mib`, yields a guard budget whose
/// room is exactly the snapshot's [`VramInfo::alloc_room`], and [`kv_stays_in_vram`] admits a
/// buffer one byte on either side of the boundary its own granularity leaves. Breaking either
/// side's use of the headroom (or letting one subtract a constant of its own) flips a case
/// here.
#[test]
fn the_guard_and_the_kv_placement_read_one_budget() {
    const GIB: u64 = 1 << 30;
    const HEADROOM: u64 = 40 << 20;
    let snap = |total: u64, available: u64, live: bool| VramInfo {
        total,
        available,
        live,
        uma: false,
        guard_headroom: HEADROOM,
        ..VramInfo::default()
    };
    let cases = [
        // A live driver budget (the RX 7900 XTX under RADV): `available` is the free figure.
        ("live", snap(24 * GIB, 20 * GIB, true)),
        // No VK_EXT_memory_budget: `available` is the whole heap and the guard counts this
        // backend's own tally as used.
        ("no-live", snap(2 * GIB, 2 * GIB, false)),
        // Mesa ANV on unified memory: the reported budget grows with unwritten allocations,
        // so its free figure is above the physical one and is still what the ceiling is cut
        // from.
        ("anv", snap(21 * GIB, 17 * GIB, true)),
        // A Windows discrete card: `heapBudget` starts near 97% of the heap.
        (
            "wddm",
            snap(24 * GIB, ((24 * GIB) as u128 * 97 / 100) as u64, true),
        ),
    ];
    let placed = SpillTally::default();
    for (name, v) in cases {
        // This backend's own tally, where it has no live budget; below the ceiling so the
        // room stays positive.
        let tracked = GIB;
        let (_, used, budget) = VulkanBackend::budget_snapshot_of(v, tracked, 0);
        assert_eq!(
            v.alloc_room(),
            v.available - HEADROOM,
            "{name}: the ceiling the fit and the placement size against"
        );
        // The room the guard leaves for a new allocation. A live `used` is measured from the
        // same free figure `alloc_room` cuts the headroom from, so it cancels; without a live
        // budget `used` is this backend's tally, which comes off the ceiling.
        let room = budget - used;
        let expect = if v.live {
            v.alloc_room()
        } else {
            v.alloc_room() - tracked
        };
        assert_eq!(room, expect, "{name}: the guard's room is the ceiling's");
        assert_eq!(
            used,
            if v.live {
                v.total - v.available
            } else {
                tracked
            }
        );
        // `kv_stays_in_vram` is the same `pool::fits_budget` over the same figures: a buffer
        // that leaves the reserve and its own size free is placed, one byte larger is not, and
        // every buffer it places is one the guard admits.
        assert!(
            kv_stays_in_vram(used, budget, 0, room / 2, &placed, None, 0),
            "{name}: a buffer leaving room for another of its size must be placed"
        );
        assert!(
            !kv_stays_in_vram(used, budget, 0, room / 2 + 1, &placed, None, 0),
            "{name}: one byte past that must not be placed"
        );
        for want in [0, room / 4, room / 2] {
            assert!(
                pool::admits(pool::Commit::Own(want), || (used, budget)),
                "{name}: the guard must admit every buffer the placement takes"
            );
        }
        assert!(!pool::admits(pool::Commit::Own(room + 1), || (
            used, budget
        )));
    }
}

/// A snapshot's `held` empty blocks are room `available` reports and the guard does not have:
/// [`VramInfo::alloc_room`] leaves them out, so a plan that sizes against it is one
/// `pool::admits` takes. Pricing the plan against the free figure, as the seam did while it
/// counted held bytes as room, prices one the guard refuses — the MX550 failure this pins.
#[test]
fn held_blocks_are_not_room_a_plan_may_count() {
    const GIB: u64 = 1 << 30;
    const HEADROOM: u64 = 40 << 20;
    const HELD: u64 = 64 << 20;
    let driver_free = GIB;
    // The free figure `vram()` reports: the driver's free bytes plus the empty blocks it holds.
    let v = VramInfo {
        total: 2 * GIB,
        available: driver_free + HELD,
        live: true,
        held: HELD,
        guard_headroom: HEADROOM,
        ..VramInfo::default()
    };
    // The guard's own figures: the live used excludes nothing (empty blocks are allocated),
    // and its budget is the driver's free figure less the headroom.
    let used = v.total - driver_free;
    let budget = used + (driver_free - HEADROOM);
    assert_eq!(
        v.alloc_room(),
        driver_free - HEADROOM,
        "the ceiling is the driver's free figure minus the headroom, without the held bytes"
    );
    assert_eq!(
        v.alloc_room(),
        v.available - HELD - HEADROOM,
        "…which is the free figure less the held blocks and the headroom"
    );
    assert!(
        pool::admits(pool::Commit::Own(v.alloc_room()), || (used, budget)),
        "a plan filling the ceiling is one the guard admits"
    );
    assert!(
        !pool::admits(pool::Commit::Own(v.alloc_room() + 1), || (used, budget)),
        "one byte past it is refused"
    );
    let counting_held = v.available - HEADROOM;
    assert!(
        counting_held > v.alloc_room(),
        "a plan counting the held blocks as room prices past the ceiling: \
         {counting_held} vs {}",
        v.alloc_room()
    );
    assert!(
        !pool::admits(pool::Commit::Own(counting_held), || (used, budget)),
        "…and the guard refuses it, which is the failure this pins"
    );
}

/// On a unified-memory device without `VK_EXT_memory_budget`, `budget_snapshot_of` adds
/// `spilled_used` to `device_used` because `total` counts every heap (including the overflow
/// heap); on a discrete device without `VK_EXT_memory_budget`, `spilled_used` lives in host RAM
/// and is left out; and with a live budget, driver usage already includes it.
#[test]
fn uma_fallback_budget_counts_spilled_bytes_while_discrete_ignores_them() {
    const GIB: u64 = 1 << 30;
    const MIB: u64 = 1 << 20;
    const HEADROOM: u64 = 40 << 20;
    let tracked = GIB;
    let spilled = 512 * MIB;

    let uma_no_budget = VramInfo {
        total: 2 * GIB,
        available: 2 * GIB,
        live: false,
        uma: true,
        guard_headroom: HEADROOM,
        ..VramInfo::default()
    };
    let (_, used, budget) = VulkanBackend::budget_snapshot_of(uma_no_budget, tracked, spilled);
    assert_eq!(used, tracked + spilled);
    assert_eq!(budget, 2 * GIB - HEADROOM);
    let room = budget - used;
    assert_eq!(room, 2 * GIB - HEADROOM - tracked - spilled);
    assert!(pool::admits(pool::Commit::Own(room), || (used, budget)));
    assert!(!pool::admits(pool::Commit::Own(room + 1), || (
        used, budget
    )));

    // Discrete without VK_EXT_memory_budget: host-spilled bytes must not charge device-local VRAM.
    let discrete_no_budget = VramInfo {
        uma: false,
        ..uma_no_budget
    };
    let (_, d_used, d_budget) =
        VulkanBackend::budget_snapshot_of(discrete_no_budget, tracked, spilled);
    assert_eq!(d_used, tracked);
    assert_eq!(d_budget - d_used, 2 * GIB - HEADROOM - tracked);

    // UMA with VK_EXT_memory_budget: live usage already covers every heap; no double-counting.
    let uma_live = VramInfo {
        total: 2 * GIB,
        available: GIB / 2,
        live: true,
        uma: true,
        guard_headroom: HEADROOM,
        ..VramInfo::default()
    };
    let (_, l_used, l_budget) = VulkanBackend::budget_snapshot_of(uma_live, tracked, spilled);
    assert_eq!(l_used, 2 * GIB - GIB / 2);
    assert_eq!(l_budget - l_used, GIB / 2 - HEADROOM);
}
