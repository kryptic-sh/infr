//! When a forward is cut into submissions.

use super::*;

/// `device.submit_dispatches` (`INFR_SUBMIT_DISPATCHES`) overrides the measured initial submit
/// cap, `0` meaning "never split"; unset keeps `initial_submit_dispatch_cap(integrated, slow)`.
/// A configured 0 is also a kill switch: a forward that would arm the splitter does not.
#[test]
#[ignore = "requires a Vulkan-capable GPU"]
fn config_submit_dispatches_zero_is_never_armed() {
    let mut cfg = test_config();
    cfg.device.submit_dispatches = Some(0);
    let be = VulkanBackend::new_with(Arc::new(cfg)).expect("VulkanBackend::new_with");
    be.observe_forward(3 * infr_core::SUBMIT_DANGER_NS, 750);
    assert_eq!(
        be.submit_dispatch_cap(),
        0,
        "INFR_SUBMIT_DISPATCHES=0 re-armed"
    );
}

/// A segment is cut by the splitter whenever its cap is reached, whatever the paged early
/// cadence says; the cadence only cuts below the cap, and either count at `0` is off.
#[test]
fn the_watchdog_cut_takes_precedence_over_early_submit() {
    assert_eq!(segment_cut(64, 64, 0, 0, 16), Some(SegmentCut::Watchdog));
    assert_eq!(segment_cut(64, 64, 0, 0, 64), Some(SegmentCut::Watchdog));
    assert_eq!(segment_cut(20, 64, 0, 0, 16), Some(SegmentCut::Early));
    assert_eq!(segment_cut(15, 64, 0, 0, 16), None);
    assert_eq!(segment_cut(20, 0, 0, 0, 16), Some(SegmentCut::Early));
    assert_eq!(segment_cut(20, 16, 0, 0, 0), Some(SegmentCut::Watchdog));
    assert_eq!(segment_cut(1_000_000, 0, 0, 0, 0), None);
}

/// The work cut: a segment of FEW dispatches whose estimated work reaches the budget is cut,
/// which the dispatch count alone (the rule before it) never did; the count cap still comes
/// first, the early cadence after, and a budget of `0` is off.
#[test]
fn the_work_cut_closes_a_heavy_segment_of_few_dispatches() {
    const MS: u64 = 1_000_000;
    assert_eq!(
        segment_cut(3, 128, 250 * MS, 250 * MS, 0),
        Some(SegmentCut::Work)
    );
    assert_eq!(segment_cut(3, 128, 249 * MS, 250 * MS, 0), None);
    assert_eq!(
        segment_cut(128, 128, 900 * MS, 250 * MS, 0),
        Some(SegmentCut::Watchdog)
    );
    assert_eq!(
        segment_cut(20, 0, 300 * MS, 250 * MS, 16),
        Some(SegmentCut::Work)
    );
    assert_eq!(segment_cut(20, 0, 300 * MS, 0, 16), Some(SegmentCut::Early));
    assert_eq!(segment_cut(3, 0, u64::MAX, 0, 0), None);
}

/// The arming rule over GPU-busy time: a never-split device arms only past the danger
/// threshold, a splitting device only tightens, and the kill switch wins over both.
#[test]
fn only_the_derived_slow_class_seed_spares_decode() {
    // The slow-class seed: prefill only.
    assert!(prefill_only_seed(None, true, false, true, 64));
    // A cap set by tuning (row, file, user) or `device.submit_dispatches` applies everywhere.
    assert!(!prefill_only_seed(None, false, false, true, 16));
    assert!(!prefill_only_seed(Some(64), true, false, true, 64));
    // Integrated devices, fast devices and a cap of 0 (no split) never take the exemption.
    assert!(!prefill_only_seed(None, true, true, true, 128));
    assert!(!prefill_only_seed(None, true, false, false, 64));
    assert!(!prefill_only_seed(None, true, false, true, 0));
}

#[test]
fn next_submit_cap_arms_only_on_long_gpu_forwards() {
    let danger = infr_core::SUBMIT_DANGER_NS;
    // A healthy discrete forward stays unsplit.
    assert_eq!(next_submit_cap(0, 40_000_000, 750, false), 0);
    // A forward that kept the GPU busy past the threshold arms, at the measured cap.
    let armed = next_submit_cap(0, 3 * danger, 750, false);
    assert_eq!(
        armed,
        infr_core::submit_cap_from_measurement(3 * danger, 750)
    );
    assert!(armed > 0 && armed < 750, "armed cap {armed}");
    // An armed device never loosens on a fast sample, and tightens on a slower one.
    assert_eq!(next_submit_cap(armed, 1_000_000, 750, false), armed);
    assert!(next_submit_cap(armed, 30 * danger, 750, false) < armed);
    // The kill switch.
    assert_eq!(next_submit_cap(0, 3 * danger, 750, true), 0);
}

/// The splitter judges a forward by its GPU time: host time inside the forward — what a paged
/// model's cold page-in is — must not arm it. One "forward" of two segments with a host sleep
/// past the danger threshold between them, judged through the same `ForwardClock` that
/// `execute_static` uses; the cap must be exactly what it was (0 on a discrete GPU, the seeded
/// integrated cap otherwise). Judged by wall time instead, this arms (discrete) or tightens to
/// the 16-dispatch floor (integrated).
#[test]
#[ignore = "requires a Vulkan-capable GPU"]
fn host_time_in_a_forward_does_not_arm_the_splitter() {
    let be = VulkanBackend::new_with(Arc::new(test_config())).expect("VulkanBackend::new_with");
    let before = be.submit_dispatch_cap();
    let buf = be.alloc(1 << 20, BufferUsage::Activations).unwrap();
    let clock = be.forward_clock();
    let rec = be.recorder().unwrap();
    rec.zero(buf.as_ref(), 1 << 18);
    let seg = rec.finish_nowait().unwrap();
    std::thread::sleep(std::time::Duration::from_nanos(
        infr_core::SUBMIT_DANGER_NS + 200_000_000,
    ));
    seg.wait().unwrap();
    let rec = be.recorder().unwrap();
    rec.seed_barrier();
    rec.zero(buf.as_ref(), 1 << 18);
    rec.finish().unwrap();
    let busy = clock.busy_ns(&be);
    assert!(
        busy < infr_core::SUBMIT_DANGER_NS / 10,
        "judged {busy} ns for two tiny segments"
    );
    clock.observe(&be, 2);
    assert_eq!(
        be.submit_dispatch_cap(),
        before,
        "host time in the forward moved the submit cap"
    );
}

/// The segment clock measures GPU work: a forward of real dispatches reports a non-zero GPU
/// time no larger than its wall time (on a device whose queue writes timestamps — every device
/// this runs on; an untimed device would fall back to wall time, which this also bounds).
#[test]
#[ignore = "requires a Vulkan-capable GPU"]
fn forward_clock_measures_gpu_time() {
    let be = VulkanBackend::new_with(Arc::new(test_config())).expect("VulkanBackend::new_with");
    let buf = be.alloc(64 << 20, BufferUsage::Activations).unwrap();
    let wall = std::time::Instant::now();
    let clock = be.forward_clock();
    let rec = be.recorder().unwrap();
    for _ in 0..8 {
        rec.zero(buf.as_ref(), 16 << 20);
    }
    rec.finish().unwrap();
    let busy = clock.busy_ns(&be);
    let wall_ns = wall.elapsed().as_nanos() as u64;
    assert!(busy > 0, "no GPU time measured");
    assert!(
        busy <= wall_ns,
        "GPU time {busy} ns exceeds wall {wall_ns} ns"
    );
}

/// `finish_timed` and `wait_timed` hand back the closing segment's GPU time on a queue that
/// writes timestamps (every device this runs on). The `None` arm (a queue family with no
/// timestamp bits) cannot be forced: `segment_ts_period` is fixed at device creation.
#[test]
#[ignore = "requires a Vulkan-capable GPU"]
fn finish_timed_returns_the_segments_gpu_time() {
    let be = VulkanBackend::new_with(Arc::new(test_config())).expect("VulkanBackend::new_with");
    assert!(
        be.shared.segment_ts_period.is_some(),
        "this device's queue writes no timestamps"
    );
    let buf = be.alloc(64 << 20, BufferUsage::Activations).unwrap();
    let wall = std::time::Instant::now();
    let rec = be.recorder().unwrap();
    for _ in 0..8 {
        rec.zero(buf.as_ref(), 16 << 20);
    }
    let ns = rec.finish_timed().unwrap();
    let wall_ns = wall.elapsed().as_nanos() as u64;
    assert!(
        ns.is_some_and(|t| t > 0 && t <= wall_ns),
        "finish_timed gave {ns:?} against {wall_ns} ns of wall time"
    );

    let wall = std::time::Instant::now();
    let rec = be.recorder().unwrap();
    rec.seed_barrier();
    for _ in 0..8 {
        rec.zero(buf.as_ref(), 16 << 20);
    }
    let ns = rec.finish_nowait().unwrap().wait_timed().unwrap();
    let wall_ns = wall.elapsed().as_nanos() as u64;
    assert!(
        ns.is_some_and(|t| t > 0 && t <= wall_ns),
        "wait_timed gave {ns:?} against {wall_ns} ns of wall time"
    );
}

#[test]
#[ignore = "requires a Vulkan-capable GPU"]
fn config_submit_dispatches_overrides_the_splitter_cap() {
    let build = |n: Option<usize>| {
        let mut cfg = test_config();
        cfg.device.submit_dispatches = n;
        VulkanBackend::new_with(Arc::new(cfg)).expect("VulkanBackend::new_with")
    };
    let dflt = build(None);
    let integrated = dflt.caps().integrated;
    assert_eq!(
        dflt.submit_dispatch_cap(),
        infr_core::initial_submit_dispatch_cap(integrated, dflt.shared.slow_device)
    );
    drop(dflt);
    assert_eq!(build(Some(7)).submit_dispatch_cap(), 7);
    assert_eq!(build(Some(0)).submit_dispatch_cap(), 0, "0 = no split");
}
