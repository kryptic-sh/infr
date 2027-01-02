//! The staleness of an entry on the int8 route, by the run's settings and what each prompt's run
//! dispatched.

use super::tests::{Q8_PLAIN, linear_tag};
use super::*;
use crate::tolerance::shadow::ShadowRunOutcome;
use infr_core::precision::{
    Acc, Act, Inconsistent, Int8Quant, Int8Variant, Phase, Precision, PrecisionReport, Untagged,
    Weight,
};

const MODEL: &str = "gemma-3-1b-it-Q4_K_M.gguf";

const fn entry(route: DefectRoute, matcher: DefectMatch) -> KnownDefect {
    KnownDefect {
        id: "test-route",
        backlog: "shadow-gate-findings",
        model: MODEL,
        config: "gpu",
        scope: DeviceScope::Any,
        route,
        matcher,
        note: "test entry",
    }
}

const fn numeric(phase: &'static str, prompts: &'static [usize]) -> DefectMatch {
    DefectMatch::Numeric {
        prompts,
        phase,
        metric: "top1",
        max_measured: 1.8,
    }
}

const MIXED_DECODE: DefectMatch = DefectMatch::MixedPhase {
    phase: "decode",
    linear_math: &["F32", "Int8/b32"],
};

const REFUSED: DefectMatch = DefectMatch::NotEmulated {
    reason_contains: "conflicted op",
};

/// A run whose prefill and decode Linears each computed in int8 or in f32.
fn report(prefill_int8: bool, decode_int8: bool) -> PrecisionReport {
    let int8_act = Act::Int8 {
        quant: Q8_PLAIN,
        fused: false,
    };
    let act = |int8| if int8 { int8_act } else { Act::F32 };
    PrecisionReport::from_tags(
        &[
            linear_tag(Phase::Prefill, 0, act(prefill_int8), "prefill_kernel"),
            linear_tag(Phase::Decode, 0, act(decode_int8), "decode_kernel"),
        ],
        &[],
        &[],
    )
}

/// A run under changed kernel settings, with one record per report, by prompt index.
fn env(reports: &[PrecisionReport]) -> RunEnv {
    let mut env = RunEnv::coopmat();
    env.kernel_settings_changed = true;
    env.int8 = reports
        .iter()
        .enumerate()
        .map(|(pi, r)| (pi, Int8Phases::from_report(Some(r))))
        .collect();
    env
}

fn pass() -> ShadowVerdict {
    ShadowVerdict::Pass {
        phases: Vec::new(),
        routing: None,
    }
}

/// A prompt whose prefill missed top-1 by `measured`.
fn failed(measured: f64) -> ShadowVerdict {
    ShadowVerdict::Fail {
        phases: Vec::new(),
        routing: None,
        reasons: vec!["top1".into()],
        structured_failures: vec![ShadowFailure::Numeric {
            phase: "prefill",
            metric: "top1",
            measured,
            message: "top1".into(),
        }],
    }
}

fn run(e: KnownDefect, env: &RunEnv, verdicts: &[ShadowVerdict]) -> KnownDefectReport {
    let prompts: Vec<_> = verdicts.iter().cloned().enumerate().collect();
    evaluate_run(&[e], MODEL, "gpu", env, &prompts, &[])
}

fn stale_prompts(r: &KnownDefectReport) -> Vec<Option<usize>> {
    r.stale_defects.iter().map(|d| d.prompt).collect()
}

fn idle_prompts(r: &KnownDefectReport) -> Vec<Option<usize>> {
    r.not_exercised.iter().map(|d| d.prompt).collect()
}

#[test]
fn an_int8_entry_that_passes_after_its_route_ran_is_stale() {
    let ran = env(&[report(true, true)]);
    for (matcher, prompt) in [
        (numeric("prefill", &[0]), Some(0)),
        (numeric("first", &[0]), Some(0)),
        (numeric("decode", &[0]), Some(0)),
        (MIXED_DECODE, None),
        (REFUSED, None),
    ] {
        let r = run(entry(DefectRoute::Int8, matcher), &ran, &[pass()]);
        assert_eq!(stale_prompts(&r), [prompt], "{matcher:?}");
        assert!(r.not_exercised.is_empty(), "{matcher:?}");
    }
}

#[test]
fn an_int8_entry_whose_route_did_not_run_is_named_as_not_exercised() {
    let idle = env(&[report(false, false)]);
    for (matcher, prompt) in [
        (numeric("prefill", &[0]), Some(0)),
        (numeric("first", &[0]), Some(0)),
        (numeric("decode", &[0]), Some(0)),
        (MIXED_DECODE, None),
        (REFUSED, None),
    ] {
        let r = run(entry(DefectRoute::Int8, matcher), &idle, &[pass()]);
        assert!(r.stale_defects.is_empty(), "{matcher:?}");
        assert_eq!(idle_prompts(&r), [prompt], "{matcher:?}");
        // The same run of an entry on another route is stale.
        let other = run(entry(DefectRoute::Other, matcher), &idle, &[pass()]);
        assert_eq!(stale_prompts(&other), [prompt], "{matcher:?}");
        assert!(other.not_exercised.is_empty(), "{matcher:?}");
    }

    let shadow = ShadowRunOutcome::finalize_for(
        MODEL,
        "gpu",
        Some(&{
            let mut e = env(&[
                report(false, false),
                report(false, false),
                report(false, false),
            ]);
            e.has_f16_coopmat = false;
            e.arch = Some("AmdRdna2");
            e.driver = Some("MESA_RADV".into());
            e
        }),
        (0..3).map(|pi| (pi, pass())).collect(),
        false,
        true,
    );
    let lines = shadow
        .format_known_defect_lines("the run")
        .expect("lines to log");
    assert!(
        lines.contains(
            "NOT_EXERCISED: known defect gemma3-1b-gpu-int8-prefill-top1-rdna2 \
             (shadow-gate-findings) on gemma-3-1b-it-Q4_K_M.gguf `gpu` [prompt 2]: not exercised"
        ),
        "{lines}"
    );
}

#[test]
fn the_shipped_settings_excuse_no_entry() {
    let mut shipped = env(&[report(false, false)]);
    shipped.kernel_settings_changed = false;
    for (matcher, prompt) in [
        (numeric("prefill", &[0]), Some(0)),
        (numeric("decode", &[0]), Some(0)),
        (MIXED_DECODE, None),
        (REFUSED, None),
    ] {
        let r = run(entry(DefectRoute::Int8, matcher), &shipped, &[pass()]);
        assert_eq!(stale_prompts(&r), [prompt], "{matcher:?}");
        assert!(r.not_exercised.is_empty(), "{matcher:?}");
    }
}

#[test]
fn an_int8_kernel_in_another_phase_does_not_exercise_an_entry() {
    let prefill_only = || report(true, false);
    let decode_only = || report(false, true);
    for (matcher, ran, other, prompt) in [
        (
            numeric("prefill", &[0]),
            prefill_only(),
            decode_only(),
            Some(0),
        ),
        (
            numeric("first", &[0]),
            prefill_only(),
            decode_only(),
            Some(0),
        ),
        (MIXED_DECODE, decode_only(), prefill_only(), None),
    ] {
        let e = entry(DefectRoute::Int8, matcher);
        let stale = run(e, &env(&[ran]), &[pass()]);
        assert_eq!(stale_prompts(&stale), [prompt], "{matcher:?}");
        let idle = run(e, &env(&[other]), &[pass()]);
        assert_eq!(idle_prompts(&idle), [prompt], "{matcher:?}");
    }
}

/// The decode rows read the KV cache the prefill wrote, so an int8 prefill can move them.
#[test]
fn an_int8_prefill_exercises_a_numeric_decode_entry() {
    let e = entry(DefectRoute::Int8, numeric("decode", &[0]));
    for r in [report(true, false), report(false, true)] {
        assert_eq!(stale_prompts(&run(e, &env(&[r]), &[pass()])), [Some(0)]);
    }
}

#[test]
fn a_matcher_without_a_phase_takes_int8_in_either() {
    for (matcher, prompt) in [
        (REFUSED, None),
        (
            DefectMatch::Numeric {
                prompts: &[0],
                phase: "routing",
                metric: "route_flips",
                max_measured: 1.0,
            },
            Some(0),
        ),
    ] {
        for r in [report(true, false), report(false, true)] {
            let stale = run(entry(DefectRoute::Int8, matcher), &env(&[r]), &[pass()]);
            assert_eq!(stale_prompts(&stale), [prompt], "{matcher:?}");
        }
    }
}

#[test]
fn every_int8_quantizer_runs_the_route() {
    let e = entry(DefectRoute::Int8, numeric("prefill", &[0]));
    for variant in [
        Int8Variant::Plain,
        Int8Variant::Outlier,
        Int8Variant::TwoCode,
    ] {
        let act = Act::Int8 {
            quant: Int8Quant {
                variant,
                ..Q8_PLAIN
            },
            fused: false,
        };
        let r = PrecisionReport::from_tags(
            &[linear_tag(Phase::Prefill, 0, act, "prefill_kernel")],
            &[],
            &[],
        );
        assert_eq!(
            stale_prompts(&run(e, &env(&[r]), &[pass()])),
            [Some(0)],
            "{variant:?}"
        );
    }
}

#[test]
fn a_match_without_int8_reports_the_route_as_wrong() {
    let e = entry(DefectRoute::Int8, numeric("prefill", &[0]));
    for ran in [true, false] {
        let r = run(e, &env(&[report(ran, ran)]), &[failed(1.0)]);
        assert_eq!(r.matched_known.len(), 1, "ran: {ran}");
        assert_eq!(r.wrong_route.len(), usize::from(!ran), "ran: {ran}");
    }

    let shadow = ShadowRunOutcome::finalize_for(
        MODEL,
        "gpu",
        Some(&{
            let mut e = env(&[
                report(false, false),
                report(false, false),
                report(false, false),
            ]);
            e.has_f16_coopmat = false;
            e.arch = Some("AmdRdna2");
            e.driver = Some("MESA_RADV".into());
            e
        }),
        vec![(2, failed(1.0))],
        false,
        true,
    );
    let lines = shadow
        .format_known_defect_lines("the run")
        .expect("lines to log");
    assert!(
        lines.contains("WRONG_ROUTE: gemma3-1b-gpu-int8-prefill-top1-rdna2 [prompt 2]"),
        "{lines}"
    );
}

#[test]
fn a_missing_record_never_excuses_an_entry() {
    let numeric = entry(DefectRoute::Int8, numeric("prefill", &[0]));
    let mixed = entry(DefectRoute::Int8, MIXED_DECODE);

    // No record of the prompt at all, and a record made without a report.
    let mut no_report = RunEnv::coopmat();
    no_report.kernel_settings_changed = true;
    no_report.int8 = vec![(0, Int8Phases::from_report(None))];
    // A phase that names no Linear says nothing of what it ran.
    let empty = env(&[PrecisionReport::default()]);
    // A dispatch the backend could not place may have been an int8 one.
    let untagged = |phase| Untagged {
        phase,
        role: infr_core::precision::OpRole::Linear,
        op: "Linear",
        kernel: Some("unplaced_kernel"),
    };
    let unplaced = env(&[PrecisionReport::from_tags(
        &[
            linear_tag(Phase::Prefill, 0, Act::F32, "prefill_kernel"),
            linear_tag(Phase::Decode, 0, Act::F32, "decode_kernel"),
        ],
        &[untagged(Phase::Prefill), untagged(Phase::Decode)],
        &[],
    )]);
    // Nor is a run without a single prompt evidence that the route did not run.
    assert_eq!(stale_prompts(&run(mixed, &RunEnv::coopmat(), &[])), [None]);
    // A dispatch that declared f32 and read an int8 buffer.
    let mut inconsistent = report(false, false);
    for (phase, math) in [
        (Phase::Prefill, &mut inconsistent.prefill),
        (Phase::Decode, &mut inconsistent.decode),
    ] {
        math.inconsistent.push(Inconsistent {
            phase,
            op: "Linear",
            graph: 1,
            index: 0,
            kernel: "f32_kernel",
            declared: Precision::Linear {
                act: Act::F32,
                weight: Weight::Widened,
                acc: Acc::F32,
            },
            read: None,
            weight: None,
        });
    }
    let inconsistent = env(&[inconsistent]);

    let mut unrecorded = RunEnv::coopmat();
    unrecorded.kernel_settings_changed = true;
    for env in [unrecorded, no_report, empty, unplaced, inconsistent] {
        assert_eq!(stale_prompts(&run(numeric, &env, &[pass()])), [Some(0)]);
        assert_eq!(stale_prompts(&run(mixed, &env, &[pass()])), [None]);
    }
}

#[test]
fn each_prompt_of_an_entry_is_judged_by_its_own_run() {
    let e = entry(DefectRoute::Int8, numeric("prefill", &[0, 1, 2]));
    // Prompt 2 has no record.
    let env = env(&[report(true, true), report(false, true)]);
    let r = run(e, &env, &[pass(), pass(), pass()]);
    assert_eq!(stale_prompts(&r), [Some(0), Some(2)]);
    assert_eq!(idle_prompts(&r), [Some(1)]);
}

#[test]
fn one_prompt_that_ran_the_route_makes_a_run_wide_entry_stale() {
    let e = entry(DefectRoute::Int8, MIXED_DECODE);
    let env = env(&[report(false, false), report(false, true)]);
    let r = run(e, &env, &[pass(), pass()]);
    assert_eq!(stale_prompts(&r), [None]);
    assert!(r.not_exercised.is_empty());
}

#[test]
fn a_failure_is_classified_alike_whether_or_not_the_route_ran() {
    let e = entry(DefectRoute::Int8, numeric("prefill", &[0]));
    for ran in [true, false] {
        let env = env(&[report(ran, ran)]);
        let within = run(e, &env, &[failed(1.0)]);
        assert_eq!(within.matched_known.len(), 1, "ran: {ran}");
        assert!(within.unexpected_failures.is_empty(), "ran: {ran}");
        assert!(within.stale_defects.is_empty(), "ran: {ran}");
        assert!(within.not_exercised.is_empty(), "ran: {ran}");
        assert_eq!(
            run(e, &env, &[failed(2.0)]).unexpected_failures.len(),
            1,
            "ran: {ran}"
        );
    }
}

#[test]
fn a_route_that_contradicts_its_entry_is_refused() {
    let readme = "- [A](shadow-gate-findings.md)\n";
    let errors = |e: KnownDefect| validate_table(&[e], readme);
    assert_eq!(
        errors(entry(DefectRoute::Int8, MIXED_DECODE)),
        Vec::<String>::new()
    );
    let mixed = errors(entry(DefectRoute::Other, MIXED_DECODE));
    assert!(
        mixed.iter().any(|e| e.contains("disagree on int8")),
        "{mixed:?}"
    );
    let float_mix = DefectMatch::MixedPhase {
        phase: "decode",
        linear_math: &["F32", "F16-operand"],
    };
    let float = errors(entry(DefectRoute::Int8, float_mix));
    assert!(
        float.iter().any(|e| e.contains("disagree on int8")),
        "{float:?}"
    );
    let float_model = errors(KnownDefect {
        model: "LFM3-1.7B-F16.gguf",
        ..entry(DefectRoute::Int8, numeric("prefill", &[0]))
    });
    assert!(
        float_model.iter().any(|e| e.contains("no Int8 row")),
        "{float_model:?}"
    );
    let no_dot = errors(KnownDefect {
        scope: DeviceScope::Targeted {
            coopmat: None,
            i8_dot: Some(false),
            float_coopmat: None,
            quant_coopmat: None,
            coopmat_fresh_acc: None,
            arch: None,
            driver: None,
            integrated: None,
            device_id: None,
        },
        ..entry(DefectRoute::Int8, numeric("prefill", &[0]))
    });
    assert!(
        no_dot.iter().any(|e| e.contains("`i8_dot` off")),
        "{no_dot:?}"
    );
    let float_config = errors(KnownDefect {
        config: "gpu-float",
        ..entry(DefectRoute::Int8, numeric("prefill", &[0]))
    });
    assert!(
        float_config.iter().any(|e| e.contains("no int8 kernel")),
        "{float_config:?}"
    );
}
