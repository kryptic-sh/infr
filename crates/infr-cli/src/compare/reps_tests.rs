use super::*;
use serde_json::json;

/// No stop is requested.
fn never() -> Stop {
    Stop::when(|| false)
}

/// `n` reps at `ts` tokens per second, each `secs` long.
fn reps(n: usize, ts: f64, secs: f64) -> Vec<Rep> {
    vec![Rep { ts, secs }; n]
}

#[test]
fn the_warm_up_ends_after_a_time_not_after_a_count() {
    let cell = Cell::pp(4, 0);
    assert_eq!(warmup_len(&cell, &reps(20, 1.0, 0.125)), 8);
    assert_eq!(warmup_len(&cell, &reps(20, 1.0, 0.25)), 4);
    assert_eq!(warmup_len(&cell, &reps(20, 1.0, 5.0)), 1, "always one");
    assert_eq!(warmup_len(&cell, &reps(3, 1.0, 0.125)), 3, "all of too few");
    assert_eq!(warmup_len(&cell, &[]), 0);
}

#[test]
fn a_ramp_inside_the_warm_up_moves_no_figure() {
    // 400 slow reps of 2 ms (0.8 s), then warm ones.
    let mut all = reps(400, 1000.0, 0.002);
    all.extend(reps(200, 2000.0, 0.002));
    let run = Run::new(&Cell::pp(4, 0), all, 3);
    assert_eq!(run.figure(), Some(2000.0));
    assert_eq!(run.first().unwrap().ts, 1000.0);
    assert_eq!(run.reps().filter(|(_, counted)| !counted).count(), 500);
    assert_eq!(run.reps().count(), 600);
}

#[test]
fn a_cell_at_depth_leaves_out_its_first_rep_alone() {
    let run = Run::new(&Cell::pp(4, 4096), reps(4, 1.0, 0.002), 3);
    assert_eq!(run.counted().len(), 3);
    assert!(!run.short(), "no floor of short reps at depth");
    assert_eq!(
        rerun_reps(
            &Cell::pp(4, 4096),
            &reps(4, 1.0, 0.002),
            3,
            WARMUP_PLAN_MARGIN
        ),
        None
    );
}

#[test]
fn short_reps_are_counted_in_numbers_and_long_ones_as_asked() {
    let cell = Cell::pp(4, 0);
    assert_eq!(
        min_counted(&cell, &reps(3, 1.0, 0.049), 3),
        SHORT_MIN_COUNTED
    );
    assert_eq!(min_counted(&cell, &reps(3, 1.0, 0.051), 3), 3);
    assert_eq!(min_counted(&cell, &reps(3, 1.0, 0.001), 50), 50);
}

#[test]
fn the_second_run_is_planned_from_the_fastest_rep_of_the_first() {
    let probe: Vec<Rep> = [0.008, 0.004, 0.002, 0.002]
        .map(|secs| Rep { ts: 1.0, secs })
        .to_vec();
    // 1 s twice over at 2 ms, and the counted reps.
    assert_eq!(
        rerun_reps(&Cell::pp(4, 0), &probe, 3, WARMUP_PLAN_MARGIN),
        Some(1000 + 20)
    );
    // A rep of more than the warm-up: the first run's `-r` and one more is all it needs.
    let long = reps(first_run_reps(3), 1.0, 1.5);
    assert_eq!(
        rerun_reps(&Cell::pp(8192, 0), &long, 3, WARMUP_PLAN_MARGIN),
        None
    );
}

#[test]
fn a_run_that_hits_the_cap_is_marked() {
    let cell = Cell::pp(2, 0);
    assert_eq!(
        rerun_reps(&cell, &reps(4, 1.0, 1e-5), 3, WARMUP_PLAN_MARGIN),
        Some(MAX_RUN_REPS)
    );
    let capped = Run::new(&cell, reps(MAX_RUN_REPS, 1.0, 0.000_2), 3);
    assert!(capped.short(), "1 s of warm-up is past the cap");
    assert_eq!(capped.figure(), None);
    assert_eq!(Figure::of(&[capped]).text(), format!("-{SHORT_MARK}"));
    let enough = Run::new(&cell, reps(MAX_RUN_REPS, 1.0, 0.000_5), 3);
    assert!(!enough.short());
    assert_eq!(Figure::of(&[enough]).text(), "1.0");
}

/// A run of one warm-up rep and then `rates`.
fn counted(rates: &[f64]) -> Run {
    let all = std::iter::once(100.0)
        .chain(rates.iter().copied())
        .map(|ts| Rep { ts, secs: 2.0 })
        .collect();
    Run::new(&Cell::pp(512, 0), all, 1)
}

#[test]
fn halves_more_than_two_percent_apart_are_marked() {
    let apart = |first: f64| counted(&[first, first, first, 100.0, 100.0, 100.0]).drifts();
    assert_eq!(apart(102.1), Some(true));
    assert_eq!(apart(97.9), Some(true));
    assert_eq!(apart(101.9), Some(false));
    assert_eq!(apart(98.1), Some(false));
    assert_eq!(counted(&[50.0, 50.0, 100.0, 100.0, 100.0]).drifts(), None);
    // The middle rep of an odd count is in neither half.
    let odd = counted(&[100.0, 100.0, 100.0, 1.0, 100.0, 100.0, 100.0]);
    assert_eq!(odd.drifts(), Some(false));
    let marked = counted(&[110.0, 110.0, 110.0, 100.0, 100.0, 100.0]);
    assert_eq!(Figure::of(&[marked]).text(), format!("105{DRIFT_MARK}"));
}

#[test]
fn the_same_times_are_treated_alike_from_either_tool() {
    let cell = Cell::pp(512, 0);
    // A slow first rep, 512 tokens at 256 t/s (2 s), then 0.5 s ones.
    let rates = [256.0, 1024.0, 1024.0];
    let infr = json!({ "reps_ts": rates });
    let llama = json!({
        "samples_ts": rates,
        "samples_ns": [2_000_000_000u64, 500_000_000u64, 500_000_000u64],
    });
    let run = |reps| Run::new(&cell, reps, 1);
    let infr = run(infr_reps(&cell, &infr, 3).unwrap());
    let llama = run(llama_reps(&llama, 3).unwrap());
    assert_eq!(infr, llama);
    assert_eq!(infr.figure(), Some(1024.0));
}

#[test]
fn a_turn_times_its_prompt_and_its_reply() {
    let row = json!({ "reps_ts": [2304.0] });
    let got = infr_reps(&Cell::pg(2048, 256, 0), &row, 1).unwrap();
    assert_eq!(
        got,
        [Rep {
            ts: 2304.0,
            secs: 1.0
        }]
    );
}

#[test]
fn a_run_without_the_reps_asked_for_is_no_result() {
    let cell = Cell::tg(64, 0);
    let short = json!({ "reps_ts": [1.0] });
    assert_eq!(
        infr_reps(&cell, &short, 4).unwrap_err(),
        "1 reps in reps_ts, expected 4"
    );
    let no_times = json!({ "samples_ts": [1.0, 2.0] });
    assert_eq!(llama_reps(&no_times, 2).unwrap_err(), "missing samples_ns");
    let zero = json!({ "reps_ts": [1.0, 0.0] });
    assert!(infr_reps(&cell, &zero, 2).is_err());
}

#[test]
fn a_cell_runs_again_only_when_it_must_and_keeps_the_second_run() {
    let mut calls = Vec::new();
    let run = measure("infr", &Cell::pp(4, 0), 1, &never(), |n| {
        calls.push(n);
        Ok::<_, Stopped>(reps(n, calls.len() as f64, 0.002))
    })
    .unwrap();
    assert_eq!(calls, [2, 1000 + 20]);
    assert_eq!(run.figure(), Some(2.0), "the second run alone");
    assert_eq!(run.reps().count(), 1000 + 20, "none of the first run's");
    assert_eq!(run.first().unwrap().ts, 2.0);

    let mut calls = Vec::new();
    let run = measure("infr", &Cell::pp(8192, 0), 1, &never(), |n| {
        calls.push(n);
        Ok::<_, Stopped>(reps(n, 1.0, 2.0))
    })
    .unwrap();
    assert_eq!(calls, [2], "-r 1 runs two and counts one");
    assert_eq!(run.counted().len(), 1);
}

/// A `pp64` run on a card that speeds up over several reps, at the rates given.
fn ramp_run(n: usize, rate: impl Fn(usize) -> f64) -> Vec<Rep> {
    (0..n)
        .map(|i| {
            let ts = rate(i);
            Rep {
                ts,
                secs: 64.0 / ts,
            }
        })
        .collect()
}

#[test]
fn a_cell_runs_until_it_counts_enough_reps() {
    let cell = Cell::pp(64, 0);
    let ramp = [838.0, 856.0, 882.0, 1029.0, 1108.0, 1455.0];
    let mut calls = Vec::new();
    let run = measure("infr", &cell, 3, &never(), |n| {
        calls.push(n);
        Ok::<_, Stopped>(ramp_run(n, |i| ramp.get(i).copied().unwrap_or(1469.0)))
    })
    .unwrap();
    assert_eq!(calls, [4, 36, 66]);
    assert!(run.counted().len() >= SHORT_MIN_COUNTED);
    assert!(!run.short());

    // Ten first reps three times slower: the second run counts nothing.
    let mut calls = Vec::new();
    let run = measure("infr", &cell, 3, &never(), |n| {
        calls.push(n);
        let slow = |i| if i < 10 { 64.0 / 0.006 } else { 64.0 / 0.002 };
        Ok::<_, Stopped>(ramp_run(n, slow))
    })
    .unwrap();
    assert_eq!(calls, [4, 354, 1020]);
    assert!(!run.short());
}

#[test]
fn the_last_run_is_planned_from_its_reps_time_and_marked_when_still_short() {
    let mut calls = Vec::new();
    let mut run = None;
    let log = crate::test_log::logged(|| {
        // Slow reps that are 2.5 times faster in every run, then far faster.
        run = Some(measure("llama-bench", &Cell::pp(64, 0), 3, &never(), |n| {
            calls.push(n);
            let secs = [0.4, 0.16, 0.064, 0.004][calls.len() - 1];
            Ok::<_, Stopped>(vec![Rep { ts: 1.0, secs }; n])
        }));
    });
    let run = run.unwrap().unwrap();
    // Ten warm-ups at 64 ms a rep and the 3 to count, far below the cap.
    assert_eq!(calls, [4, 8, 16, 160]);
    assert_eq!(calls.len(), MAX_MEASURE_RUNS);
    assert!(run.short());
    assert_eq!(Figure::of(&[run]).text(), format!("-{SHORT_MARK}"));
    assert!(
        log.contains("llama-bench pp64@d0: too few reps counted, running again with 160"),
        "{log}"
    );
}

/// A run of `cell` of these rates, each rep timing 8192 tokens.
fn rated(cell: Cell, rates: &[f64]) -> Run {
    let reps = rates
        .iter()
        .map(|&ts| Rep {
            ts,
            secs: 8192.0 / ts,
        })
        .collect();
    Run::new(&cell, reps, 3)
}

fn slow(cell: Cell, rounds: &[[f64; 4]]) -> bool {
    let runs: Vec<Run> = rounds.iter().map(|r| rated(cell, r)).collect();
    Figure::of(&runs).slow_reps()
}

#[test]
fn a_counted_rep_far_under_a_left_out_one_is_slow() {
    let round = |first| [first, 88.0, 101.0, 79.0];
    assert!(slow(Cell::pp(8192, 0), &[round(914.0), round(906.0)]));
}

#[test]
fn a_slow_rep_in_either_round_marks_the_cell() {
    let cell = Cell::pp(4096, 0);
    let steady = [1408.0, 1406.0, 1406.0, 1402.0];
    let dropping = [1408.0, 1408.0, 1405.0, 85.0];
    assert!(!slow(cell, &[steady, steady]));
    assert!(slow(cell, &[steady, dropping]));
    assert!(slow(cell, &[dropping, steady]));
    assert!(slow(cell, &[[1377.0, 1375.0, 360.0, 676.0]]));
}

#[test]
fn a_round_slow_throughout_is_judged_by_the_other_round_s_fastest_rep() {
    let cell = Cell::pp(4096, 0);
    assert!(slow(cell, &[[1000.0; 4], [400.0; 4]]));
    assert!(!slow(cell, &[[400.0; 4]]));
}

#[test]
fn a_slow_first_rep_that_is_left_out_marks_nothing() {
    let round = [637.0, 870.0, 871.0, 872.0];
    assert!(!slow(Cell::pp(8192, 0), &[round, round]));
}

#[test]
fn a_rep_of_at_least_half_the_fastest_is_not_slow() {
    let deep = Cell::tg(64, 16384);
    assert!(!slow(deep, &[[79.7, 79.8, 53.4, 79.8]]));
    assert!(!slow(deep, &[[100.0, 100.0, 50.0, 100.0]]));
    assert!(slow(deep, &[[100.0, 100.0, 49.9, 100.0]]));
    assert!(slow(deep, &[[100.0, 100.0, 40.0, 100.0]]));
}

#[test]
fn slow_reps_on_either_side_leave_no_ratio_and_name_the_tool() {
    let cell = Cell::pp(8192, 0);
    let fig = |rates: &[f64]| Figure::of(&[rated(cell, rates)]);
    let steady = fig(&[100.0, 100.0, 100.0, 100.0]);
    let bad = fig(&[100.0, 100.0, 10.0, 100.0]);
    assert!(bad.text().ends_with(SLOW_MARK), "{}", bad.text());
    assert!(!steady.text().contains(SLOW_MARK), "{}", steady.text());

    assert_eq!(ratio(Some(&steady), Some(&steady)), Some(1.0));
    assert_eq!(slow_note(Some(&steady), Some(&steady)), None);
    for (i, l, tools) in [
        (Some(&bad), Some(&steady), "infr"),
        (Some(&steady), Some(&bad), "llama.cpp"),
        (Some(&bad), Some(&bad), "infr, llama.cpp"),
        (None, Some(&bad), "llama.cpp"),
    ] {
        assert_eq!(ratio(i, l), None, "{tools}");
        assert_eq!(
            slow_note(i, l),
            Some(format!("not comparable: slow reps ({tools})"))
        );
    }
    assert!(rule_note().contains("not comparable"), "{}", rule_note());
}

/// [`measure`] a `pp512` cell at `-r 3` whose first run is all `first` t/s and every later one
/// all `later`. A first run of under a second a rep leaves too few counted, so it is replaced.
fn measured(first: f64, later: f64) -> Figure {
    let mut runs = 0;
    let run = measure("t", &Cell::pp(512, 0), 3, &never(), |n| {
        runs += 1;
        let ts = if runs == 1 { first } else { later };
        Ok::<_, Stopped>(vec![
            Rep {
                ts,
                secs: 512.0 / ts
            };
            n
        ])
    })
    .unwrap();
    assert!(runs > 1, "the first run was to be replaced");
    Figure::of(&[run])
}

#[test]
fn a_replaced_run_s_fast_reps_still_judge_the_rerun() {
    assert!(measured(1400.0, 400.0).slow_reps());
    assert!(!measured(1400.0, 1400.0).slow_reps());
    assert!(!measured(600.0, 1400.0).slow_reps());
}

/// A stop that comes during a run whose reps are too few starts no replacement, and the run that
/// ended is no figure.
#[test]
fn a_stop_starts_no_replacement_run() {
    let ran = std::rc::Rc::new(std::cell::Cell::new(0));
    let seen = ran.clone();
    let stop = Stop::when(move || seen.get() >= 1);
    let run = measure("infr", &Cell::pp(4, 0), 1, &stop, |n| {
        ran.set(ran.get() + 1);
        Ok::<_, Stopped>(reps(n, 1.0, 0.002))
    });
    assert_eq!(run, Err(Stopped));
    assert_eq!(ran.get(), 1);
    // Nor the first one, once it is requested.
    let run = measure("infr", &Cell::pp(4, 0), 1, &stop, |n| {
        ran.set(ran.get() + 1);
        Ok::<_, Stopped>(reps(n, 1.0, 2.0))
    });
    assert_eq!(run, Err(Stopped));
    assert_eq!(ran.get(), 1);
}
