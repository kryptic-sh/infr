//! When a forward is cut into submissions.

use super::*;
use infr_core::graph::{Graph, Op};
use infr_core::{DType, TensorDesc};

/// `submit.initial_dispatches` overrides the measured initial submit cap, `0` meaning "never
/// split"; unset keeps `initial_submit_dispatch_cap(integrated, slow)`. An explicit `0` is also
/// the kill switch: a forward that would arm the splitter does not.
#[test]
#[ignore = "requires a Vulkan-capable GPU"]
fn explicit_submit_initial_dispatches_zero_is_never_armed() {
    let mut cfg = test_config();
    cfg.kernels
        .vulkan
        .tune
        .pin("submit.initial_dispatches", "0");
    let be = VulkanBackend::new_with(Arc::new(cfg)).expect("VulkanBackend::new_with");
    let slow = 3 * infr_core::SUBMIT_DANGER_NS;
    be.observe_forward(slow, 750, Phase::Prefill);
    be.observe_forward(slow, 750, Phase::Decode);
    be.observe_replay(std::time::Duration::from_nanos(slow), 1, 750);
    assert_eq!(
        be.decode_submit_cap(),
        0,
        "submit.initial_dispatches=0 re-armed decode"
    );
    assert_eq!(
        be.submit_dispatch_cap(),
        0,
        "submit.initial_dispatches=0 re-armed"
    );
}

/// The explicit `0` kill switch vs the derived `0` default: only an explicit `0`
/// (`!initial_cap_is_derived`) acts as the kill switch; the derived discrete default `0` starts
/// unsplit and stays armable.
#[test]
fn submit_split_kill_switch_requires_explicit_zero() {
    assert!(!submit_split_kill_switch(true, 0));
    assert!(submit_split_kill_switch(false, 0));
    assert!(!submit_split_kill_switch(true, 64));
    assert!(!submit_split_kill_switch(false, 64));
}

/// The arming rule over GPU-busy time: a never-split device arms only past the danger
/// threshold, a splitting device only tightens, and the kill switch wins over both.
#[test]
fn only_the_derived_slow_class_seed_spares_decode() {
    // The slow-class seed: prefill only.
    assert!(prefill_only_seed(true, false, true, 64));
    // A cap set by tuning (row, file, user) applies everywhere.
    assert!(!prefill_only_seed(false, false, true, 16));
    assert!(!prefill_only_seed(false, false, true, 64));
    // Integrated devices, fast devices and a cap of 0 (no split) never take the exemption.
    assert!(!prefill_only_seed(true, true, true, 128));
    assert!(!prefill_only_seed(true, false, false, 64));
    assert!(!prefill_only_seed(true, false, true, 0));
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

/// Decode has a cap of its own only where the cap starts at the derived default of no split.
#[test]
fn only_a_device_that_never_splits_by_default_gives_decode_its_own_cap() {
    let derived = |integrated, slow| {
        let cap = infr_core::initial_submit_dispatch_cap(integrated, slow);
        separate_decode_cap(true, cap)
    };
    assert!(derived(false, false));
    // Integrated and slow-class devices keep the rules they have.
    assert!(!derived(true, false) && !derived(false, true) && !derived(true, true));
    // A cap somebody chose, the kill switch included, holds for every forward.
    assert!(!separate_decode_cap(false, 0));
    assert!(!separate_decode_cap(false, 64));
}

/// A replay arms decode by the splitter's rule and lowers an armed cap only when its step is
/// itself past the danger threshold.
#[test]
fn a_replay_lowers_an_armed_cap_only_past_the_danger_threshold() {
    let danger = infr_core::SUBMIT_DANGER_NS;
    assert_eq!(next_replay_cap(0, danger - 1, 750, false), 0);
    let armed = next_replay_cap(0, 2 * danger, 750, false);
    assert_eq!(armed, next_submit_cap(0, 2 * danger, 750, false));
    assert!(armed > 0);
    // `next_submit_cap` alone would lower the cap here: 0.9 s over few dispatches.
    let hiccup = danger / 10 * 9;
    assert!(next_submit_cap(armed, hiccup, 100, false) < armed);
    assert_eq!(next_replay_cap(armed, hiccup, 100, false), armed);
    assert!(next_replay_cap(armed, 8 * danger, 750, false) < armed);
    assert_eq!(next_replay_cap(0, 2 * danger, 750, true), 0);
}

/// A chain holds what fits in half the danger time at its cache's pace, and none runs where no
/// pace speaks for the depth.
#[test]
fn a_chain_is_as_long_as_its_caches_pace_allows() {
    let pace = |ms: u64, depth| {
        Some(Pace {
            step_ns: ms * 1_000_000,
            depth,
        })
    };
    assert_eq!(chain_steps(None, 0), 0, "a new cache");
    assert_eq!(chain_steps(pace(40, 100), 100), 12);
    assert_eq!(chain_steps(pace(62, 100), 100), 8);
    assert_eq!(chain_steps(pace(130, 100), 100), 3);
    // A card this slow must never open with a chain of 8, 2.4 s in one submit.
    assert_eq!(chain_steps(pace(300, 100), 100), 1);
    assert_eq!(chain_steps(pace(1200, 100), 100), 0);
    // Trusted up to twice the depth it was measured at, and a shallow one up to twice 1,024.
    assert_eq!(chain_steps(pace(40, 5000), 10_000), 12);
    assert_eq!(chain_steps(pace(40, 5000), 10_001), 0);
    assert_eq!(chain_steps(pace(40, 1), 2048), 12);
    assert_eq!(chain_steps(pace(40, 1), 2049), 0);
    assert_eq!(chain_steps(pace(40, 5000), 1), 12, "shallower is faster");
    assert_eq!(
        chain_steps(pace(0, 1), 1),
        500_000_000,
        "no division by zero"
    );
}

/// What `execute_static` files a forward's time under: decode while every `Linear` takes one row,
/// prefill as soon as one takes more, wherever it stands.
#[test]
fn a_forward_with_a_linear_of_several_rows_is_a_prefill() {
    let of = |rows: &[usize]| {
        let mut g = Graph::new();
        for &m in rows {
            let x = g.input(TensorDesc::new(vec![m, 32], DType::F32));
            let weight = g.weight(TensorDesc::new(vec![32, 32], DType::F32));
            let dst = g.output(TensorDesc::new(vec![m, 32], DType::F32));
            g.push(Op::Linear {
                x,
                weight,
                dst,
                m: m as u32,
                in_f: 32,
                out_f: 32,
                w_off: 0,
            });
        }
        Phase::of(&g)
    };
    assert_eq!(of(&[1, 1]), Phase::Decode);
    assert_eq!(of(&[2]), Phase::Prefill);
    assert_eq!(of(&[1, 2]), Phase::Prefill);
    assert_eq!(of(&[2, 1]), Phase::Prefill);
}

/// A slow prefill leaves decode whole, and a slow decode step leaves prefill whole.
#[test]
#[ignore = "requires a Vulkan-capable GPU"]
fn each_phase_arms_only_its_own_cap() {
    let slow = 3 * infr_core::SUBMIT_DANGER_NS;
    let build = || VulkanBackend::new_with(Arc::new(test_config())).expect("a backend");
    let be = build();
    if !be.shared.separate_decode_cap {
        infr_testkit::note_skip(&"this device keeps one submit cap for every forward");
        return;
    }
    be.observe_forward(slow, 750, Phase::Prefill);
    assert!(be.submit_dispatch_cap() > 0);
    assert_eq!(be.decode_submit_cap(), 0, "a slow prefill armed decode");
    assert_eq!(be.max_decode_chain(), usize::MAX, "it ended chained decode");
    let armed = next_submit_cap(0, slow, 750, false);
    let be = build();
    be.observe_forward(slow, 750, Phase::Decode);
    assert_eq!(
        (be.submit_dispatch_cap(), be.decode_submit_cap()),
        (0, armed)
    );
    assert_eq!(be.max_decode_chain(), 1);
    // A chain is judged by one of its steps.
    let be = build();
    let step = std::time::Duration::from_nanos(slow);
    be.observe_replay(step / 8, 8, 750);
    assert_eq!(be.decode_submit_cap(), 0);
    be.observe_replay(step * 8, 8, 750);
    assert_eq!(
        (be.submit_dispatch_cap(), be.decode_submit_cap()),
        (0, armed)
    );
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
    clock.observe(&be, 2, Phase::Prefill);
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
fn submit_initial_dispatches_overrides_the_splitter_cap() {
    let build = |n: Option<usize>| {
        let mut cfg = test_config();
        if let Some(cap) = n {
            cfg.kernels
                .vulkan
                .tune
                .pin("submit.initial_dispatches", &cap.to_string());
        }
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
