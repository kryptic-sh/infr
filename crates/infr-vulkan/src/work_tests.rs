use super::*;

const MS: u64 = 1_000_000;

/// The limit the watchdogs were measured at, about 2 s (`docs/internals/dispatch.md` sections
/// 0d and 0e), written out here and not taken from the module's constants: these tests are what
/// says the constants respect it.
const MEASURED_LIMIT_NS: u64 = 2_000 * MS;

/// The integrated GPU here (2 CUs): its per-row GEMV over the SmolLM3 gate/up weight at 512
/// rows measured about 1.57 s, the reproduction's heaviest dispatch.
fn igpu() -> WorkModel {
    WorkModel::new(default_budget_ms(true), prior_gflops(2), true, true)
}

/// Whether `kernel` has a learned rate in `m`, from a timed dispatch or a segment.
fn learned(m: &WorkModel, kernel: &str) -> bool {
    m.measured_gflops().iter().any(|&(k, _)| k == kernel)
}

#[test]
fn the_prior_follows_compute_units_and_assumes_the_weakest_part_when_unknown() {
    assert_eq!(prior_gflops(2), 16);
    assert_eq!(prior_gflops(96), 768);
    assert_eq!(prior_gflops(0), prior_gflops(PRIOR_UNKNOWN_CU));
    assert_eq!(default_budget_ms(true), 250);
    assert_eq!(default_budget_ms(false), 500);
}

/// With estimates corrected to what the GPU measures, a submit's estimate is its real time,
/// and a submit holds up to `SUBMIT_BUDGETS` budgets: on every device class that is at most
/// half the watchdog's limit by default.
#[test]
fn a_full_submit_of_true_estimates_keeps_half_the_limit_free() {
    for reset_prone in [true, false] {
        let budget = u64::from(default_budget_ms(reset_prone)) * MS;
        assert!(
            SUBMIT_BUDGETS * budget <= MEASURED_LIMIT_NS / 2,
            "reset_prone {reset_prone}: a full submit is {} ms",
            SUBMIT_BUDGETS * budget / MS
        );
    }
}

/// The first forward on the integrated GPU, before anything is measured: the prior must not
/// be optimistic about the dispatch that was reset, so it is split into ranges of at most
/// the budget by the prior's own reckoning, which is slower than the real kernel.
#[test]
fn the_first_forward_prior_is_conservative_on_the_slow_device() {
    let m = igpu();
    let flops = gemm_flops(512, 2048, 22016);
    let est = m.estimate("gemv", Family::Gemv, flops);
    assert!(!learned(&m, "gemv"));
    let measured_ns = 1_570 * MS;
    assert!(
        est >= measured_ns,
        "prior {} ms under the measured {} ms",
        est / MS,
        measured_ns / MS
    );
    let pieces = m.pieces(est, 172);
    assert!(
        measured_ns / u64::from(pieces) <= m.budget_ns(),
        "{pieces} ranges leave a real range over the budget"
    );
    // The old rule, a bound on dispatches only, never cut a single dispatch.
    assert!(pieces > 1);
}

/// The RX 7900 XTX's device facts.
fn fast() -> WorkModel {
    WorkModel::new(default_budget_ms(false), prior_gflops(96), true, false)
}

/// On the RX 7900 XTX, by the prior alone, the default-batch GEMMs of the models run there
/// stay whole, and Qwen3-1.7B's are not even timed.
#[test]
fn a_fast_device_at_default_batch_keeps_its_dispatches_whole() {
    let m = fast();
    // Qwen3-1.7B gate/up at 512 rows on the coopmat GEMM, and Qwen3-14B's at 1024 rows.
    let small = m.estimate("g", Family::Matrix, gemm_flops(512, 2048, 12288));
    let large = m.estimate("g", Family::Matrix, gemm_flops(1024, 5120, 34816));
    for est in [small, large] {
        assert_eq!(m.pieces(est, 1 << 16), 1);
        assert!(est < m.budget_ns() / 4, "{} ms", est / MS);
    }
    assert!(!m.watch(small));
}

/// The tagged GEMMs of one SmolLM3-3B layer (width 2048, feed-forward 11008, 4 of 16 heads'
/// worth of K and V) at `rows` rows, as `(kernel, FLOPs)`: the K-quant file keeps some
/// weights in a second format, so a forward runs two kernels.
fn smollm3_layer(rows: usize) -> [(&'static str, u64); 6] {
    [
        ("q4k", gemm_flops(rows, 2048, 2048)),      // q
        ("q4k", gemm_flops(rows, 2048, 512)),       // k
        ("q6k", gemm_flops(rows, 2048, 512)),       // v
        ("q4k", gemm_flops(rows, 2048, 2048)),      // o
        ("q4k", gemm_flops(rows, 2048, 2 * 11008)), // gate and up, fused
        ("q6k", gemm_flops(rows, 11008, 2048)),     // down
    ]
}

const SMOLLM3_LAYERS: u64 = 36;

/// The estimated work of a whole SmolLM3-3B prefill forward at `rows` rows, and the same as
/// one segment's work.
fn smollm3_forward(m: &WorkModel, rows: usize) -> (u64, SegmentWork) {
    let mut work = SegmentWork::default();
    let mut ns = 0;
    for (kernel, flops) in smollm3_layer(rows) {
        ns += SMOLLM3_LAYERS * m.estimate(kernel, Family::Matrix, flops);
        work.add(kernel, Family::Matrix, SMOLLM3_LAYERS * flops);
    }
    (ns, work)
}

/// A whole prefill forward of a 3B model at the default 1024-row batch stays under the fast
/// device's budget by the prior alone, so no submit is closed by work. Under the reset-prone
/// budget the same estimate would cut it.
#[test]
fn a_fast_device_forward_at_default_batch_takes_no_work_cut() {
    let m = fast();
    let (forward, _) = smollm3_forward(&m, 1024);
    assert!(
        crate::segment_cut(1, 0, forward, m.budget_ns(), 0).is_none(),
        "{} ms of estimated work",
        forward / MS
    );
    let prone = u64::from(default_budget_ms(true)) * MS;
    assert_eq!(
        crate::segment_cut(1, 0, forward, prone, 0),
        Some(crate::SegmentCut::Work)
    );
}

/// The rows and the GPU time of the case the segment correction exists for: a SmolLM3-3B
/// forward on the RX 7900 XTX whose GEMMs are all too light to be timed and whose prior
/// passes the budget. The time is half of what the 4096-row forward measured there
/// (2026-11-22, about 850 ms), not a measurement of its own.
const UNTIMED_ROWS: usize = 2048;
const UNTIMED_FORWARD_NS: u64 = 425 * MS;

/// By the prior that forward passes the budget, so it is cut on every pass, and nothing in
/// it is timed. Once a segment's GPU time has been set against its estimate, the same
/// forward is estimated under the budget, never under what it measured, and is left whole.
#[test]
fn a_segment_faster_than_its_prior_stops_the_cuts_it_caused() {
    let m = fast();
    for (kernel, flops) in smollm3_layer(UNTIMED_ROWS) {
        assert!(!m.watch(m.estimate(kernel, Family::Matrix, flops)));
    }
    let (by_prior, work) = smollm3_forward(&m, UNTIMED_ROWS);
    assert_eq!(
        crate::segment_cut(1, 0, by_prior, m.budget_ns(), 0),
        Some(crate::SegmentCut::Work),
        "{} ms by the prior",
        by_prior / MS
    );
    // Before any segment completes nothing has moved: a first forward runs on the prior.
    assert_eq!(smollm3_forward(&m, UNTIMED_ROWS).0, by_prior);
    assert!(m.measured_gflops().is_empty());

    m.calibrate(&work, UNTIMED_FORWARD_NS);
    let (after, _) = smollm3_forward(&m, UNTIMED_ROWS);
    assert!(after >= UNTIMED_FORWARD_NS, "{after} ns under the measured");
    assert!(after < by_prior);
    assert_eq!(crate::segment_cut(1, 0, after, m.budget_ns(), 0), None);
}

/// When the gain bound does not hold a kernel back, a segment of untimed kernels is estimated
/// afterwards at exactly what it measured (each dispatch's estimate rounds up a nanosecond).
#[test]
fn a_corrected_segment_is_estimated_at_what_it_measured() {
    let m = fast();
    let (by_prior, work) = smollm3_forward(&m, UNTIMED_ROWS);
    let measured = by_prior - by_prior / 4;
    m.calibrate(&work, measured);
    let (after, _) = smollm3_forward(&m, UNTIMED_ROWS);
    assert!(
        after >= measured,
        "{after} ns under the measured {measured}"
    );
    assert!(after - measured < MS, "{} ms", after / MS);
}

/// A segment's time can only make an estimate less pessimistic: a segment that ran slower
/// than estimated changes nothing (its untagged work may be the whole difference), a faster
/// one lowers it again, and once a dispatch of the kernel has been timed, segments leave it
/// alone.
#[test]
fn a_segment_only_lowers_an_estimate_and_a_timed_dispatch_settles_it() {
    let m = igpu();
    let flops = gemm_flops(64, 2048, 2048);
    let mut work = SegmentWork::default();
    work.add("dp4a", Family::Int8, flops);
    let prior = m.estimate("dp4a", Family::Int8, flops);
    let est = |m: &WorkModel| m.estimate("dp4a", Family::Int8, flops);
    let tenths = |n: u64| prior * n / 10;

    m.calibrate(&work, 3 * prior);
    assert!(!learned(&m, "dp4a"));
    assert_eq!(est(&m), prior);

    m.calibrate(&work, tenths(8));
    assert!(est(&m).abs_diff(tenths(8)) <= 1, "{}", est(&m));
    m.calibrate(&work, tenths(6));
    assert!(est(&m).abs_diff(tenths(6)) <= 1, "{}", est(&m));
    // Slower than the estimate now is: nothing moves.
    m.calibrate(&work, tenths(7));
    assert!(est(&m).abs_diff(tenths(6)) <= 1, "{}", est(&m));

    // A timed dispatch ends what the segments made of the kernel: with one sample the
    // estimate is back at the prior, and a faster segment no longer moves it.
    m.record("dp4a", Family::Int8, flops, tenths(5));
    assert_eq!(est(&m), prior);
    m.calibrate(&work, tenths(4));
    assert_eq!(est(&m), prior);
    // A full window of timed samples settles it, and segments still leave it alone.
    for _ in 1..TIMED_WINDOW {
        m.record("dp4a", Family::Int8, flops, tenths(5));
    }
    assert!(est(&m).abs_diff(tenths(5)) <= 1, "{}", est(&m));
    m.calibrate(&work, tenths(4));
    assert!(est(&m).abs_diff(tenths(5)) <= 1, "{}", est(&m));
}

/// A small forward first (a short prompt: its GPU time is mostly per-dispatch overhead, so
/// it reads close to the prior) must not fix the estimate the large forward after it gets:
/// the large one is cut once, by the estimate the small one left, and not again.
#[test]
fn a_small_first_forward_does_not_keep_a_large_one_cut() {
    let m = fast();
    let (small_est, small) = smollm3_forward(&m, 64);
    m.calibrate(&small, small_est - small_est / 25);
    let (first, work) = smollm3_forward(&m, UNTIMED_ROWS);
    assert_eq!(
        crate::segment_cut(1, 0, first, m.budget_ns(), 0),
        Some(crate::SegmentCut::Work)
    );
    m.calibrate(&work, UNTIMED_FORWARD_NS);
    let (after, _) = smollm3_forward(&m, UNTIMED_ROWS);
    assert!(after >= UNTIMED_FORWARD_NS, "{after} ns");
    assert_eq!(crate::segment_cut(1, 0, after, m.budget_ns(), 0), None);
}

/// In a segment that mixes a timed kernel with an untimed one, the untimed one is corrected
/// as if it had taken the whole segment: it moves only when the segment ran faster than the
/// untimed kernel's own estimate, the timed kernel never moves, and the segment's estimate
/// stays at or above what it measured.
#[test]
fn an_untimed_kernel_is_corrected_as_if_it_took_the_whole_segment() {
    let (heavy, light) = (gemm_flops(512, 2048, 22016), gemm_flops(512, 2048, 512));
    let mut work = SegmentWork::default();
    work.add("timed", Family::Int8, heavy);
    work.add("fresh", Family::Int8, light);
    let model = || {
        let m = igpu();
        m.record("timed", Family::Int8, heavy, 150 * MS);
        m
    };
    let timed = model().estimate("timed", Family::Int8, heavy);
    let fresh = model().estimate("fresh", Family::Int8, light);
    // The segment ran faster than its whole estimate, but not faster than the untimed
    // kernel's share of it: no evidence about that kernel, nothing moves.
    for measured in [timed + fresh - MS, timed, fresh + MS] {
        let m = model();
        m.calibrate(&work, measured);
        assert!(!learned(&m, "fresh"), "measured {measured}");
        assert_eq!(m.estimate("fresh", Family::Int8, light), fresh);
    }
    // Faster than the untimed kernel's own estimate: it cannot have taken longer.
    for measured in [fresh - MS, fresh / 2, MS] {
        let m = model();
        m.calibrate(&work, measured);
        assert_eq!(m.estimate("timed", Family::Int8, heavy), timed);
        let after = m.estimate("fresh", Family::Int8, light);
        assert!(after < fresh, "measured {measured}: nothing was corrected");
        assert!(after >= measured, "measured {measured}: estimated {after}");
    }
}

/// The sequence that must not move an untimed kernel: a timed kernel whose rate latched on
/// one slow sample, so every later segment holding both reads faster than its estimate. The
/// untimed kernel's prior is exact here, and segment after segment says nothing about it;
/// subtracting the timed kernel's overstated share from the measured time would take the
/// untimed one toward the gain floor a step at a time.
#[test]
fn a_slow_timed_kernel_does_not_push_an_untimed_one_toward_the_floor() {
    let m = igpu();
    let (t_flops, u_flops) = (gemm_flops(512, 2048, 22016), gemm_flops(512, 2048, 4096));
    let u_prior = m.estimate("u", Family::Int8, u_flops);
    // The timed kernel really takes 100 ms; its one sample read 250.
    let t_real = 100 * MS;
    m.record("t", Family::Int8, t_flops, 250 * MS);
    assert!(m.estimate("t", Family::Int8, t_flops) > 2 * t_real);
    let mut work = SegmentWork::default();
    work.add("t", Family::Int8, t_flops);
    work.add("u", Family::Int8, u_flops);
    for _ in 0..32 {
        m.calibrate(&work, t_real + u_prior);
    }
    assert!(!learned(&m, "u"), "the untimed kernel was corrected");
    assert_eq!(m.estimate("u", Family::Int8, u_flops), u_prior);
}

/// No reading takes a kernel past the gain bound from its prior, and one of no time is not a
/// reading: a timed dispatch that read zero or far too short (it overlapped earlier work),
/// or a segment that read almost nothing, would otherwise put the kernel's estimate at
/// nothing for the rest of the process, outside both the split and the submit cut.
#[test]
fn a_bad_reading_cannot_take_a_kernel_out_of_the_bound() {
    let flops = gemm_flops(512, 2048, 22016);
    let prior = igpu().estimate("gemv", Family::Gemv, flops);
    let floor = (prior as f64 / max_prior_gain(igpu().budget_ns(), true)) as u64;
    assert!(floor < prior);

    let zero = igpu();
    zero.record("gemv", Family::Gemv, flops, 0);
    assert!(!learned(&zero, "gemv"), "a zero-time sample was kept");
    assert_eq!(zero.estimate("gemv", Family::Gemv, flops), prior);
    let mut work = SegmentWork::default();
    work.add("gemv", Family::Gemv, flops);
    zero.calibrate(&work, 0);
    assert_eq!(zero.estimate("gemv", Family::Gemv, flops), prior);

    let short = igpu();
    for _ in 0..TIMED_WINDOW {
        short.record("gemv", Family::Gemv, flops, 1);
    }
    let est = short.estimate("gemv", Family::Gemv, flops);
    assert!(
        est.abs_diff(floor) <= 1,
        "{est} ns against a floor of {floor}"
    );
    // Still a dispatch the bound cuts and times.
    assert!(short.pieces(est, 172) > 1);
    assert!(short.watch(est));
    // A real, slower sample then raises it.
    short.record("gemv", Family::Gemv, flops, prior / 2);
    assert!(
        short
            .estimate("gemv", Family::Gemv, flops)
            .abs_diff(prior / 2)
            <= 1
    );

    let segment = igpu();
    segment.calibrate(&work, 1);
    let est = segment.estimate("gemv", Family::Gemv, flops);
    assert!(
        est.abs_diff(floor) <= 1,
        "{est} ns against a floor of {floor}"
    );
}

/// What the gain bound is for. Take a kernel whose prior is exact, let bad readings (a timed
/// dispatch and a segment that both read almost nothing) put its estimate at the floor, and
/// fill a submit with as much of it as a submit can hold by estimate, `SUBMIT_BUDGETS`
/// budgets. Its real time, at the prior's rate, must stay under the watchdog's limit, with a
/// quarter of the limit to spare on a reset-prone device: for the default budgets and for
/// budgets a user sets.
#[test]
fn a_submit_estimated_at_the_gain_floor_stays_under_the_watchdog() {
    let cases = [
        (default_budget_ms(true), true),
        (default_budget_ms(false), false),
        (40, true),
        (100, false),
        (600, true),
        (900, false),
    ];
    for (budget_ms, reset_prone) in cases {
        for timed in [true, false] {
            let m = WorkModel::new(budget_ms, prior_gflops(2), true, reset_prone);
            let unit = gemm_flops(64, 2048, 2048);
            let real_unit = m.estimate("k", Family::Gemv, unit);
            if timed {
                for _ in 0..TIMED_WINDOW {
                    m.record("k", Family::Gemv, unit, 1);
                }
            } else {
                let mut work = SegmentWork::default();
                work.add("k", Family::Gemv, unit);
                m.calibrate(&work, 1);
            }
            let floor_unit = m.estimate("k", Family::Gemv, unit);
            // As many dispatches as a submit holds by estimate, and their real time.
            let held = (SUBMIT_BUDGETS * m.budget_ns()).div_ceil(floor_unit);
            let real = held * real_unit;
            let ceiling = if reset_prone {
                MEASURED_LIMIT_NS * 3 / 4
            } else {
                MEASURED_LIMIT_NS
            };
            // One dispatch of rounding: `held` rounds up to a whole dispatch.
            assert!(
                real <= ceiling + real_unit,
                "budget {budget_ms} ms, reset_prone {reset_prone}, timed {timed}: a full \
                 submit at the floor really runs {} ms",
                real / MS
            );
        }
    }
    // Under a budget too large for any gain to be safe, nothing lowers an estimate: a fast
    // timed window leaves it at the prior, and a segment does not even list the kernel as
    // learned. A slow sample still raises it.
    let m = WorkModel::new(1500, prior_gflops(2), true, true);
    let unit = gemm_flops(64, 2048, 2048);
    let prior = m.estimate("k", Family::Gemv, unit);
    let mut work = SegmentWork::default();
    work.add("k", Family::Gemv, unit);
    m.calibrate(&work, 1);
    assert!(
        !learned(&m, "k"),
        "a kernel that did not move is listed as learned"
    );
    for _ in 0..TIMED_WINDOW {
        m.record("k", Family::Gemv, unit, 1);
    }
    assert_eq!(m.estimate("k", Family::Gemv, unit), prior);
    m.record("k", Family::Gemv, unit, 2 * prior);
    assert!(m.estimate("k", Family::Gemv, unit) > prior);
}

/// Lowering a kernel's rate takes `TIMED_WINDOW` fast readings in a row from its very first
/// sample: the prior stands in for the samples it does not have yet. One fast reading alone
/// would otherwise take the estimate to the gain floor, and where that is under the timing
/// threshold the kernel would never be timed again. A first reading slower than the prior
/// raises the estimate at once.
#[test]
fn a_first_fast_sample_does_not_lower_an_estimate_on_its_own() {
    let flops = gemm_flops(512, 2048, 22016);
    let est = |m: &WorkModel| m.estimate("dp4a", Family::Int8, flops);
    let m = igpu();
    let prior = est(&m);
    for sample in 1..TIMED_WINDOW {
        m.record("dp4a", Family::Int8, flops, 1);
        assert_eq!(est(&m), prior, "lowered after {sample} sample(s)");
        assert!(m.watch(est(&m)), "no longer timed after {sample} sample(s)");
    }
    m.record("dp4a", Family::Int8, flops, 1);
    assert!(
        est(&m) < prior,
        "a full window of fast readings changed nothing"
    );

    let slow = igpu();
    slow.record("dp4a", Family::Int8, flops, 2 * prior);
    assert!(est(&slow).abs_diff(2 * prior) <= 2, "{}", est(&slow));
}

/// A timed kernel's rate is the slowest of its last `TIMED_WINDOW` samples: a slower one
/// raises the rate at once, and a faster one lowers it only when the slower ones have left
/// the window.
#[test]
fn a_timed_rate_is_the_slowest_of_the_last_few_samples() {
    let m = igpu();
    let flops = gemm_flops(512, 2048, 22016);
    let prior = m.estimate("dp4a", Family::Int8, flops);
    let est = |m: &WorkModel| m.estimate("dp4a", Family::Int8, flops);
    for _ in 0..TIMED_WINDOW {
        m.record("dp4a", Family::Int8, flops, 150 * MS);
    }
    assert!(learned(&m, "dp4a"));
    assert!(est(&m) < prior);
    assert!(est(&m).abs_diff(150 * MS) < MS);
    // A faster sample does not lower it while the slower one is in the window; a slower one
    // raises it.
    m.record("dp4a", Family::Int8, flops, 130 * MS);
    assert!(est(&m).abs_diff(150 * MS) < MS);
    m.record("dp4a", Family::Int8, flops, 200 * MS);
    assert!(est(&m).abs_diff(200 * MS) < MS);
    // Per kernel: another kernel keeps its prior.
    assert!(!learned(&m, "mmq"));
}

/// One slow outlier (another program held the GPU during that dispatch) does not stay: the
/// estimate is back at the kernel's usual time once `TIMED_WINDOW` later samples have pushed
/// it out, and not before. The other direction cannot be reached by one reading: a single
/// fast sample among usual ones changes nothing.
#[test]
fn a_slow_outlier_is_forgotten_after_a_window_of_samples() {
    let m = igpu();
    let flops = gemm_flops(512, 2048, 22016);
    let est = |m: &WorkModel| m.estimate("dp4a", Family::Int8, flops);
    let usual = 150 * MS;
    m.record("dp4a", Family::Int8, flops, usual);
    m.record("dp4a", Family::Int8, flops, 20 * usual);
    let high = est(&m);
    assert!(high > 2 * usual, "{} ms", high / MS);
    for _ in 1..TIMED_WINDOW {
        m.record("dp4a", Family::Int8, flops, usual);
        assert_eq!(est(&m), high, "the outlier left the window early");
    }
    m.record("dp4a", Family::Int8, flops, usual);
    assert!(est(&m).abs_diff(usual) < MS, "{} ms", est(&m) / MS);

    m.record("dp4a", Family::Int8, flops, usual * 2 / 3);
    assert!(est(&m).abs_diff(usual) < MS, "one fast sample lowered it");
}

/// A sample far on the slow side of the prior is held at `MAX_PRIOR_SLOWDOWN` times the
/// prior, so a garbage reading cannot cut the kernel into one range per workgroup.
#[test]
fn a_sample_is_bounded_on_the_slow_side_too() {
    let m = igpu();
    let flops = gemm_flops(512, 2048, 22016);
    let prior = m.estimate("gemv", Family::Gemv, flops);
    m.record("gemv", Family::Gemv, flops, u64::MAX / 2);
    let est = m.estimate("gemv", Family::Gemv, flops);
    let bound = (prior as f64 * MAX_PRIOR_SLOWDOWN) as u64;
    assert!(est.abs_diff(bound) <= MAX_PRIOR_SLOWDOWN as u64, "{est} ns");
}

/// A timestamp counter narrower than 64 bits wraps, and an interval across the wrap is the
/// difference under the counter's mask: taken over 64 bits it reads as nearly 2^64 ticks,
/// which the model would take for the slowest sample a kernel ever had.
#[test]
fn an_interval_across_a_timestamp_wrap_is_read_under_the_valid_bits() {
    for bits in [32u32, 36, 48] {
        let top = 1u64 << bits;
        assert_eq!(ticks_between(top - 100, 400, bits), 500, "{bits} bits");
        assert_eq!(ticks_between(1000, 1500, bits), 500, "{bits} bits");
        // What the unmasked difference reads.
        assert!(400u64.wrapping_sub(top - 100) > u64::MAX / 2);
    }
    assert_eq!(ticks_between(u64::MAX - 99, 400, 64), 500);
    assert_eq!(ticks_between(7, 7, 36), 0);
}

#[test]
fn a_dispatch_is_cut_only_past_the_budget() {
    let m = igpu();
    assert_eq!(m.pieces(m.budget_ns(), 100), 1);
    assert_eq!(m.pieces(m.budget_ns() + 1, 100), 2);
    assert_eq!(m.pieces(10 * m.budget_ns(), 100), 10);
    // Never more ranges than workgroups along the cut dimension.
    assert_eq!(m.pieces(10 * m.budget_ns(), 3), 3);
    let off = WorkModel::new(0, 16, true, true);
    assert!(!off.enabled());
    assert_eq!(off.pieces(u64::MAX, 100), 1);
    assert!(!off.watch(u64::MAX));
}

#[test]
fn ranges_cover_the_grid_once() {
    for (extent, pieces) in [(172u32, 7u32), (10, 10), (5, 9), (1, 4), (65535, 2)] {
        let r: Vec<_> = ranges(extent, pieces).collect();
        assert_eq!(r.len() as u32, pieces.min(extent));
        let mut next = 0;
        for &(base, n) in &r {
            assert_eq!(base, next);
            assert!(n >= 1);
            next += n;
        }
        assert_eq!(next, extent);
        let (lo, hi) = r
            .iter()
            .fold((u32::MAX, 0), |(lo, hi), &(_, n)| (lo.min(n), hi.max(n)));
        assert!(hi - lo <= 1);
    }
}

/// A user's budget wins: a larger one keeps a dispatch whole that the default would cut.
#[test]
fn a_user_budget_wins() {
    let flops = gemm_flops(512, 2048, 22016);
    let dflt = igpu();
    let est = dflt.estimate("g", Family::Gemv, flops);
    assert!(dflt.pieces(est, 172) > 1);
    let big = WorkModel::new(600_000 / 10, prior_gflops(2), true, true);
    assert_eq!(big.pieces(est, 172), 1);
}

/// A causal prefill of latent attention at GLM-4.7-Flash's head dimensions, from the start.
fn mla_work() -> MlaWork {
    MlaWork {
        rows: 512,
        n_head: 20,
        kv_len: 512,
        pos: 0,
        mask_type: 0,
        window: 0,
        canvas_lo: 0,
        kv_lora_rank: 512,
        qk_nope_dim: 192,
        qk_rope_dim: 64,
        v_head_dim: 256,
    }
}

#[test]
fn mla_work_grows_with_rows_heads_and_keys() {
    let base = mla_work();
    for more in [
        MlaWork { rows: 1024, ..base },
        MlaWork { n_head: 40, ..base },
        MlaWork {
            kv_len: 4096,
            pos: 3584,
            ..base
        },
    ] {
        assert!(more.flops() > base.flops(), "{more:?}");
    }
}

/// Each part is counted: the matrix products with no keys to attend to, the matrices' two
/// dimensions, and each key.
#[test]
fn mla_work_counts_the_matrices_and_the_keys() {
    let no_keys = MlaWork {
        mask_type: 2,
        canvas_lo: 512,
        ..mla_work()
    };
    let matrix = 2 * 512 * (192 + 256) * MLA_MATRIX_WEIGHT;
    assert_eq!(no_keys.flops(), 512 * 20 * matrix);
    let per_key = 2 * (512 + 64) + 2 * 512;
    let one_key = MlaWork {
        canvas_lo: 511,
        ..no_keys
    };
    assert_eq!(one_key.flops() - no_keys.flops(), 512 * 20 * per_key);
    for wider in [
        MlaWork {
            qk_nope_dim: 384,
            ..no_keys
        },
        MlaWork {
            v_head_dim: 512,
            ..no_keys
        },
    ] {
        assert!(wider.flops() > no_keys.flops(), "{wider:?}");
    }
}

/// The keys follow the shader's range: the mean over the rows of a causal prefill, cut by a
/// window, and the whole span of a canvas.
#[test]
fn mla_work_counts_the_keys_the_mask_lets_a_row_attend() {
    let base = mla_work();
    assert_eq!(base.keys(), 257);
    let deep = MlaWork {
        kv_len: 4096,
        pos: 3584,
        ..base
    };
    assert_eq!(deep.keys(), 3841);
    assert_eq!(
        MlaWork {
            window: 100,
            ..deep
        }
        .keys(),
        100
    );
    let sliding = MlaWork {
        mask_type: 1,
        window: 64,
        ..deep
    };
    assert_eq!(sliding.keys(), 64);
    let canvas = MlaWork {
        mask_type: 2,
        canvas_lo: 96,
        ..deep
    };
    assert_eq!(canvas.keys(), 4000);
}

/// Fewer workgroups than `MLA_FILL_GROUPS` are charged as that many, so one row costs no less
/// than the floor; past it the work follows the rows.
#[test]
fn mla_work_charges_a_small_grid_as_a_full_one() {
    let at = |rows| {
        MlaWork {
            rows,
            kv_len: 4096,
            pos: 4096,
            ..mla_work()
        }
        .flops()
    };
    let group = at(128) / (128 * 20);
    assert_eq!(at(1), MLA_FILL_GROUPS * group);
    assert_eq!(at(6), MLA_FILL_GROUPS * group);
    assert_eq!(at(7), 7 * 20 * group);
}

#[test]
fn mla_work_saturates_instead_of_overflowing() {
    let huge = MlaWork {
        rows: u32::MAX,
        n_head: u32::MAX,
        kv_len: u32::MAX,
        pos: u32::MAX,
        mask_type: 0,
        window: 0,
        canvas_lo: 0,
        kv_lora_rank: u32::MAX,
        qk_nope_dim: u32::MAX,
        qk_rope_dim: u32::MAX,
        v_head_dim: u32::MAX,
    };
    assert_eq!(huge.flops(), u64::MAX);
}

/// The prior is never faster than latent attention was measured to run, one dispatch at a time,
/// on the two cards of the table in `docs/internals/dispatch.md`, "The work model": the slower of
/// `mla_sg` and `mla` in each row, at the head dimensions of [`mla_work`] with every row attending
/// all the keys.
#[test]
fn the_latent_attention_prior_is_no_faster_than_the_measured_dispatches() {
    /// Rows, keys, and the microseconds of the slower build.
    type Measured = (u32, u32, u64);
    // Compute units, whether integrated, and the dispatches.
    let cards: [(u32, bool, &[Measured]); 2] = [
        (
            32,
            false,
            &[
                (32, 512, 17_400),
                (512, 512, 227_000),
                (32, 4096, 24_400),
                (128, 4096, 89_800),
                (32, 32768, 191_000),
                (1, 512, 950),
                (1, 4096, 7_100),
                (1, 32768, 79_000),
            ],
        ),
        (
            2,
            true,
            &[
                (16, 512, 261_000),
                (4, 512, 73_400),
                (4, 4096, 121_000),
                (1, 512, 20_400),
                (1, 16384, 67_900),
            ],
        ),
    ];
    for (compute_units, integrated, dispatches) in cards {
        let model = WorkModel::new(
            default_budget_ms(integrated),
            prior_gflops(compute_units),
            true,
            integrated,
        );
        for &(rows, keys, measured_us) in dispatches {
            let work = MlaWork {
                rows,
                kv_len: keys,
                pos: keys - 1,
                ..mla_work()
            };
            assert_eq!(work.keys(), u64::from(keys));
            let prior_ns = model.estimate("mla", Family::Latent, work.flops());
            assert!(
                prior_ns >= measured_us * 1_000,
                "{compute_units} CUs, {rows} rows, {keys} keys: the prior's {} us is under the \
                 measured {measured_us} us",
                prior_ns / 1_000
            );
        }
    }
}
