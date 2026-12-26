//! GPU logits within tolerance of the CPU reference (`docs/testing/gpu-tolerance.md`).
//!
//! Each case runs the CPU reference backend (`kernels.cpu.reference`) greedily on a prompt, then
//! teacher-forces the very same tokens through the Vulkan seam and compares the two backends'
//! full-vocabulary logits at every position — the batched prefill's rows (at two chunk heights)
//! and one decode step per generated token — with `infr_llama::tolerance`'s metrics, against the
//! tolerance table for the model's path class. Each case then generates greedily on the
//! production path and holds the chained and the replayed decode to that per-token one, and the
//! tokens to the reference. The evaluation is `infr_llama::tolerance::gate`, the one
//! `infr tune check` runs; `support/forced.rs` opens the cases and drives it.
//!
//! ```text
//! INFR_DEV=Vulkan0 cargo nextest run -p infr-llama --release --test gpu_tolerance \
//!   --run-ignored all --test-threads 1 --no-capture
//! ```

#[path = "support/forced.rs"]
mod forced;

/// What a planted bug's run comes to.
#[path = "support/catch.rs"]
mod catch;
/// The gate driven by a stand-in device (`infr_llama::tolerance::gate::Device`).
#[path = "support/device.rs"]
mod device;

/// What the gate holds a switched card to, on the synthetic llama.
#[path = "switched/mod.rs"]
mod switched;

/// A test of this binary run in a child process.
#[path = "support/child.rs"]
mod child;

/// A skipped case is named at the end of its test.
#[path = "not_scored/mod.rs"]
mod not_scored;

/// The reference cache's tests on synthetic models (`infr_llama::tolerance::oracle`).
#[path = "support/oracle.rs"]
mod oracle;

/// Metal measured against the CPU reference.
#[cfg(target_os = "macos")]
#[path = "support/metal.rs"]
mod metal;

/// A device run saved and scored later, and its tests.
#[path = "support/saved.rs"]
mod saved;
#[path = "support/saved/saved_tests.rs"]
mod saved_tests;

/// The gate in three steps, a saved run among them.
#[path = "support/steps.rs"]
mod steps;

/// The planted-bug demonstrations, built only with the `mutations` feature.
#[cfg(feature = "mutations")]
#[path = "planted/mod.rs"]
mod planted;

#[test]
fn forced_run_reproduces_the_cpu_reference_on_every_path() {
    forced::self_check_on_a_synthetic_llama();
}

#[test]
fn forced_run_reads_back_and_takes_a_routing_on_the_cpu() {
    forced::self_check_on_a_synthetic_moe();
}

#[test]
fn forced_run_scores_exactly_the_tail_it_names() {
    forced::self_check_tail_head();
}

/// The CPU reference's evaluation of `test` against `clean` on the synthetic llama, as a verdict
/// with no greedy half: what `settle` is given.
fn synthetic_verdict(
    clean: &forced::Case,
    test: &forced::Case,
) -> infr_llama::tolerance::gate::Verdict {
    use infr_llama::tolerance::gate;
    const TABLE: &str = "synthetic-f32";
    let reference = forced::reference(clean);
    let runs = gate::runs_for(TABLE).expect("the synthetic model's row");
    let cmp = gate::Comparison {
        key: TABLE,
        table: TABLE,
        reference: &reference,
        test,
        on: infr_llama::seam::ForcedOn::CpuReference,
        emulated: false,
        gate_mode: gate::GateMode::TableWithShadow,
        switched: infr_llama::tolerance::switch_over::SWITCHED_DEVICES,
    };
    infr_llama::tolerance::gate::Verdict {
        forced: gate::evaluate_with(&cmp, &runs, |_, _, _, _| {}, &mut |_| {})
            .expect("the evaluation ran"),
        greedy: Default::default(),
    }
}

/// What `settle` panics with, `None` when it does not.
fn settle_panic(verdict: &infr_llama::tolerance::gate::Verdict) -> Option<String> {
    std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        forced::settle("the model", verdict)
    }))
    .err()
    .map(|p| {
        p.downcast_ref::<String>()
            .cloned()
            .unwrap_or_else(|| "a panic with no message".to_string())
    })
}

fn settle_fails(verdict: &infr_llama::tolerance::gate::Verdict) -> bool {
    settle_panic(verdict).is_some()
}

/// `settle` fails on bound failures and harness faults alike (there is no report-only mode),
/// and names both in its one panic when both are present.
#[test]
fn settle_fails_on_bound_and_harness_failures() {
    let clean = forced::open_case("synthetic-f32").expect("synthetic model");
    let scaled = forced::open_case_scaled("synthetic-f32", Some((RED_TENSOR, RED_SCALE)))
        .expect("synthetic model");
    let nan = forced::open_case_scaled("synthetic-f32", Some((RED_TENSOR, f32::NAN)))
        .expect("synthetic model");

    let green = synthetic_verdict(&clean, &clean);
    assert!(green.failures().is_empty(), "{:?}", green.failures());
    assert!(!settle_fails(&green));

    // Past its rows, and nothing else wrong: a bound failure only.
    let over = synthetic_verdict(&clean, &scaled);
    assert!(
        !over.bound_failures().is_empty(),
        "the scaled model met its rows"
    );
    assert!(
        over.harness_failures().is_empty(),
        "{:?}",
        over.harness_failures()
    );
    assert!(settle_fails(&over), "a bound failure passed settle");

    // Non-finite logits: scored as a row that cannot be, which is a harness fault.
    let broken = synthetic_verdict(&clean, &nan);
    assert!(
        broken.harness_failures().iter().any(|f| f.contains("NaN")),
        "{:?}",
        broken.failures()
    );
    assert!(
        broken.bound_failures().is_empty(),
        "{:?}",
        broken.bound_failures()
    );
    assert!(settle_fails(&broken), "NaN logits passed settle");

    // A run with both a harness fault and a bound failure names both in its one panic.
    let mut both = over.clone();
    both.forced.failures.extend(broken.harness_failures());
    let why = settle_panic(&both).expect("a harness fault passed");
    assert!(why.contains("failed in the harness"), "{why}");
    assert!(why.contains("NaN"), "{why}");
    assert!(
        why.contains(&over.bound_failures()[0]),
        "settle hid the bound failures: {why}"
    );
}

/// A stand-in dispatch of a Linear whose activations are `act`, as a backend would tag it.
fn linear_tag(
    phase: infr_core::precision::Phase,
    index: u32,
    act: infr_core::precision::Act,
    kernel: &'static str,
) -> infr_core::precision::DispatchTag {
    use infr_core::precision::{Acc, Act, DispatchTag, MinSum, OpRole, Part, Precision, Weight};
    let (weight, acc) = match act {
        Act::Int8 { .. } => (
            Weight::Int8Codes {
                min: MinSum::Stored,
            },
            Acc::I32,
        ),
        _ => (Weight::Widened, Acc::F32),
    };
    DispatchTag {
        phase,
        role: OpRole::Linear,
        op: "Linear",
        graph: 1,
        index,
        part: Part::Whole,
        prec: Some(Precision::Linear { act, weight, acc }),
        rounds: None,
        kv: None,
        kernel,
        router_row: false,
        order: None,
    }
}

/// The report of a run whose prefill and decode Linears both compute in f32.
fn f32_report() -> infr_core::precision::PrecisionReport {
    use infr_core::precision::{Act, Phase, PrecisionReport};
    PrecisionReport::from_tags(
        &[
            linear_tag(Phase::Prefill, 0, Act::F32, "native_gemm_fma"),
            linear_tag(Phase::Decode, 0, Act::F32, "native_q4k"),
        ],
        &[],
        &[],
    )
}

/// The report of a run whose prefill mixes f32 and f16 Linears.
fn mixed_linear_report() -> infr_core::precision::PrecisionReport {
    use infr_core::precision::{Act, Phase, PrecisionReport};
    PrecisionReport::from_tags(
        &[
            linear_tag(Phase::Prefill, 0, Act::F32, "native_q4k"),
            linear_tag(Phase::Prefill, 1, Act::F16, "native_gemm_warp_q4k"),
            linear_tag(Phase::Decode, 0, Act::F32, "native_q4k"),
        ],
        &[],
        &[],
    )
}

/// An emulation that rounds nothing: the f32 reference itself.
fn f32_emulation() -> Result<infr_cpu::emulation::Emulation, infr_cpu::emulation::Refusal> {
    use infr_core::precision::Round;
    use infr_cpu::emulation::{ActEmu, Emulation, LinearEmu};
    Ok(Emulation::uniform(
        LinearEmu {
            act: ActEmu::None,
            weight: Round::None,
            min: infr_core::precision::MinSum::None,
        },
        Round::None,
    ))
}

/// In [`gate::GateMode::TableWithShadow`] on a device not switched over,
/// shadow gate failures are recorded on [`gate::RunOutcome::shadow`] and logged without failing
/// the existing `TABLE` verdict, and a mixed phase is logged and no failure. Under
/// [`gate::GateMode::Emulated`] (opt-in YaRN), the shadow gate holds the verdict: an in-bound
/// emulated run passes even when its f32 distance exceeds the non-YaRN `TABLE` row, while an
/// over-bound emulated run, mixed or not, or an unemulatable run that reported precision fails; a
/// Metal-like run (`precision: None`) is gracefully marked `not_exercised`.
#[test]
fn shadow_gate_and_yarn_emulated_gating_behave_as_specified() {
    use infr_core::precision::{Act, Phase, PrecisionReport, Round};
    use infr_cpu::emulation::{ActEmu, Emulation, LinearEmu};
    use infr_llama::tolerance::gate::{self, Comparison, GateMode};
    use infr_llama::tolerance::shadow::ShadowRunStatus;

    let clean = forced::open_case("synthetic-f32").expect("synthetic model");
    let scaled = forced::open_case_scaled("synthetic-f32", Some((RED_TENSOR, RED_SCALE)))
        .expect("synthetic model");
    let reference = forced::reference(&clean);
    let runs = [("gpu", Float)];

    let clean_f32_report = f32_report();
    let mixed_report = mixed_linear_report();

    // 1. TableWithShadow: a mixed phase inside its bounds passes the shadow verdict and logs the
    //    mix; over them it fails that verdict and logs `shadow: FAIL`, without the shadow gate
    //    failing the TABLE evaluation.
    let cmp_shadow = Comparison {
        key: "synthetic-f32",
        table: "synthetic-f32",
        reference: &reference,
        test: &clean,
        on: infr_llama::seam::ForcedOn::CpuReference,
        emulated: true,
        gate_mode: GateMode::TableWithShadow,
        switched: infr_llama::tolerance::switch_over::SWITCHED_DEVICES,
    };
    for over in [false, true] {
        let mut shadow_log = String::new();
        let eval_shadow = gate::evaluate_with_emulation(
            &cmp_shadow,
            &runs,
            |_, _, _, _| {},
            |_, _, g| {
                g.precision = Some(mixed_report.clone());
                if over {
                    let rows = 0..g.prefill_rows;
                    switched::boost_top_token(g, rows);
                }
            },
            |_| f32_emulation(),
            &mut |ev| shadow_log.push_str(&ev.to_string()),
        )
        .expect("shadow evaluation ran");
        // The boosted rows may break the `TABLE` row itself; inside the bound nothing fails.
        if over {
            assert!(
                !eval_shadow.failures.iter().any(|f| f.contains("shadow")),
                "shadow mode must not fail TABLE verdict: {:?}",
                eval_shadow.failures
            );
        } else {
            assert!(
                eval_shadow.failures.is_empty(),
                "{:?}",
                eval_shadow.failures
            );
        }
        let s = eval_shadow.runs[0]
            .shadow
            .as_ref()
            .expect("shadow outcome present");
        assert!(
            shadow_log.contains("mixed Linear data types"),
            "{shadow_log}"
        );
        if over {
            assert_eq!(s.status, ShadowRunStatus::Fail);
            assert!(
                s.failures
                    .iter()
                    .any(|f| f.contains("prefill [F32]: kl_max")),
                "{:?}",
                s.failures
            );
            assert!(shadow_log.contains("shadow: FAIL"), "{shadow_log}");
        } else {
            assert_eq!(s.status, ShadowRunStatus::Pass, "{:?}", s.failures);
            assert!(!shadow_log.contains("FAIL"), "{shadow_log}");
        }
    }

    // 2. Emulated gating (YaRN): when a run's logits match its emulated reference even though
    //    its f32 distance exceeds the non-YaRN TABLE row, GateMode::Emulated PASSES.
    //    Simulate a run whose logits are those of `bf16`-rounded activations (far past
    //    `synthetic-f32`'s Float TABLE row against f32) while matching its own emulated reference.
    let bf16_emu = || {
        Ok(Emulation::uniform(
            LinearEmu {
                act: ActEmu::Round(Round::Bf16),
                weight: Round::None,
                min: infr_core::precision::MinSum::None,
            },
            Round::None,
        ))
    };
    let bf16_report = PrecisionReport::from_tags(
        &[
            linear_tag(Phase::Prefill, 0, Act::Bf16, "native_gemm_warp_bf16"),
            linear_tag(Phase::Decode, 0, Act::Bf16, "native_gemv_bf16"),
        ],
        &[],
        &[],
    );
    // Precompute the emulated bf16 logits so the stand-in GPU run produces them directly.
    let bf16_runs: Vec<_> = reference
        .runs
        .iter()
        .zip(&clean.prompts)
        .map(|(r, ids)| {
            let emu = infr_llama::tolerance::oracle::Emulated {
                emulation: std::sync::Arc::new(bf16_emu().unwrap()),
                shape: r.shape,
            };
            let q = infr_llama::tolerance::oracle::Query::along(
                r,
                clean.head(ids),
                r.routing.as_ref(),
                None,
            );
            reference
                .oracle()
                .run_emulated(&q, &emu)
                .expect("bf16 emulated run")
        })
        .collect();
    // Confirm the bf16 run really exceeds `synthetic-f32`'s TABLE Float row against f32.
    let row_entry = infr_llama::tolerance::lookup("synthetic-f32", Float).unwrap();
    let f32_score_p2 = gate::try_score(
        &reference.runs[2],
        &bf16_runs[2],
        row_entry.steady.near_tie,
        row_entry.first.near_tie,
    )
    .unwrap();
    assert!(
        !row_entry.steady.violations(&f32_score_p2.decode).is_empty()
            || !row_entry
                .steady
                .violations(&f32_score_p2.prefill)
                .is_empty(),
        "test setup must exceed non-YaRN TABLE row against f32: {:?}",
        f32_score_p2
    );
    let cmp_emu_pass = Comparison {
        key: "synthetic-f32",
        table: "synthetic-f32",
        reference: &reference,
        test: &clean,
        on: infr_llama::seam::ForcedOn::CpuReference,
        emulated: true,
        gate_mode: GateMode::Emulated,
        switched: infr_llama::tolerance::switch_over::SWITCHED_DEVICES,
    };
    let eval_yarn_pass = gate::evaluate_with_emulation(
        &cmp_emu_pass,
        &runs,
        |_, _, _, _| {},
        |pi, _, g| {
            g.logits.clone_from(&bf16_runs[pi].logits);
            g.precision = Some(bf16_report.clone());
        },
        |_| bf16_emu(),
        &mut |_| {},
    )
    .expect("emulated gating ran");
    assert!(
        eval_yarn_pass.failures.is_empty(),
        "in-bound emulated run must pass GateMode::Emulated even past TABLE: {:?}",
        eval_yarn_pass.failures
    );
    assert_eq!(
        eval_yarn_pass.runs[0].shadow.as_ref().unwrap().status,
        ShadowRunStatus::Pass
    );

    // 3. Emulated gating: an over-bound emulated run (`scaled` weights) FAILS the gating verdict.
    let cmp_emu_over = Comparison {
        key: "synthetic-f32",
        table: "synthetic-f32",
        reference: &reference,
        test: &scaled,
        on: infr_llama::seam::ForcedOn::CpuReference,
        emulated: true,
        gate_mode: GateMode::Emulated,
        switched: infr_llama::tolerance::switch_over::SWITCHED_DEVICES,
    };
    let eval_yarn_fail = gate::evaluate_with_emulation(
        &cmp_emu_over,
        &runs,
        |_, _, _, _| {},
        |_, _, g| g.precision = Some(clean_f32_report.clone()),
        |_| f32_emulation(),
        &mut |_| {},
    )
    .expect("emulated gating ran");
    assert!(
        !eval_yarn_fail.bound_failures.is_empty(),
        "over-bound emulated run must fail GateMode::Emulated"
    );
    assert!(
        eval_yarn_fail
            .bound_failures
            .iter()
            .any(|f| f.contains("kl_max")),
        "{:?}",
        eval_yarn_fail.bound_failures
    );

    // 4. Emulated gating: a mixed phase over its strictest limit FAILS the gating verdict.
    let eval_yarn_mixed = gate::evaluate_with_emulation(
        &cmp_emu_pass,
        &runs,
        |_, _, _, _| {},
        |_, _, g| {
            g.precision = Some(mixed_report.clone());
            let rows = 0..g.prefill_rows;
            switched::boost_top_token(g, rows);
        },
        |_| f32_emulation(),
        &mut |_| {},
    )
    .expect("emulated gating ran");
    assert!(
        eval_yarn_mixed
            .bound_failures
            .iter()
            .any(|f| f.contains("prefill [F32]: kl_max")),
        "{:?}",
        eval_yarn_mixed.bound_failures
    );

    check_refused_prompts(&cmp_emu_pass, &runs);
}

/// How emulated gating judges a prompt it could not emulate: a refused or conflicted prompt is
/// recorded as not exercised while enough others are scored, but a run with no emulated prompt and
/// a broken report both fail.
fn check_refused_prompts(
    cmp_emu_pass: &infr_llama::tolerance::gate::Comparison,
    runs: &[(&str, infr_llama::tolerance::PathClass)],
) {
    use infr_core::precision::{Act, OpRole, Phase, PrecisionReport, Untagged};
    use infr_cpu::emulation::Emulation;
    use infr_llama::tolerance::gate;
    let clean_f32_report = f32_report();

    // 1. Emulated gating: a run with precision reported whose emulation is refused on every prompt
    //    FAILS, while a Metal-like run (`precision: None`) gracefully records `not_exercised`.
    let eval_yarn_refused = gate::evaluate_with_emulation(
        cmp_emu_pass,
        runs,
        |_, _, _, _| {},
        |_, _, g| g.precision = Some(clean_f32_report.clone()),
        Emulation::from_report,
        &mut |_| {},
    )
    .expect("emulated gating ran");
    assert!(
        eval_yarn_refused
            .failures
            .iter()
            .any(|f| f.contains("no prompt could be emulated")),
        "{:?}",
        eval_yarn_refused.failures
    );

    let eval_yarn_metal = gate::evaluate_with_emulation(
        cmp_emu_pass,
        runs,
        |_, _, _, _| {},
        |_, _, g| g.precision = None,
        Emulation::from_report,
        &mut |_| {},
    )
    .expect("emulated gating ran");
    assert!(
        eval_yarn_metal.failures.is_empty(),
        "precision: None (Metal) must not fail GateMode::Emulated: {:?}",
        eval_yarn_metal.failures
    );
    assert!(
        eval_yarn_metal
            .not_exercised
            .iter()
            .any(|n| n.contains("no precision")),
        "{:?}",
        eval_yarn_metal.not_exercised
    );

    // 2. Emulated gating, partial NotEmulated:
    //    (a) 1 conflicted prompt + 2 emulated passing prompts (clearing MIN_TOP1_SCORED) PASSES
    //        and records the conflicted prompt in `not_exercised`.
    let conflicted_report = PrecisionReport::from_tags(
        &[
            linear_tag(Phase::Prefill, 0, Act::F32, "native_q4k"),
            linear_tag(Phase::Prefill, 0, Act::F16, "native_gemm_warp_q4k"),
            linear_tag(Phase::Decode, 0, Act::F32, "native_q4k"),
        ],
        &[],
        &[],
    );
    assert!(!conflicted_report.prefill.conflicts.is_empty());
    let eval_yarn_partial_conflict = gate::evaluate_with_emulation(
        cmp_emu_pass,
        runs,
        |_, _, _, _| {},
        |pi, _, g| {
            g.precision = Some(if pi == 0 {
                conflicted_report.clone()
            } else {
                clean_f32_report.clone()
            });
        },
        |rep| {
            if rep.conflicts().next().is_some() {
                Emulation::from_report(rep)
            } else {
                f32_emulation()
            }
        },
        &mut |_| {},
    )
    .expect("emulated gating ran");
    assert!(
        eval_yarn_partial_conflict.failures.is_empty(),
        "1 conflicted prompt with 2 passing emulated prompts should pass: {:?}",
        eval_yarn_partial_conflict.failures
    );
    assert!(
        eval_yarn_partial_conflict
            .not_exercised
            .iter()
            .any(|n| n.contains("prompt 0") && n.contains("conflicted")),
        "{:?}",
        eval_yarn_partial_conflict.not_exercised
    );

    //    (b) 1 prompt with an untagged dispatch FAILS immediately even when the other 2 prompts
    //        are emulated and pass.
    let untagged_report = PrecisionReport::from_tags(
        &[
            linear_tag(Phase::Prefill, 0, Act::F32, "native_gemm_fma"),
            linear_tag(Phase::Decode, 0, Act::F32, "native_q4k"),
        ],
        &[Untagged {
            phase: Phase::Prefill,
            role: OpRole::Linear,
            op: "Linear",
            kernel: Some("unmarked_linear"),
        }],
        &[],
    );
    let eval_yarn_untagged = gate::evaluate_with_emulation(
        cmp_emu_pass,
        runs,
        |_, _, _, _| {},
        |pi, _, g| {
            g.precision = Some(if pi == 0 {
                untagged_report.clone()
            } else {
                clean_f32_report.clone()
            });
        },
        |rep| {
            if rep.untagged().next().is_some() {
                Emulation::from_report(rep)
            } else {
                f32_emulation()
            }
        },
        &mut |_| {},
    )
    .expect("emulated gating ran");
    assert!(
        eval_yarn_untagged
            .failures
            .iter()
            .any(|f| f.contains("prompt 0")
                && f.contains("emulation refused on broken precision report")),
        "{:?}",
        eval_yarn_untagged.failures
    );
}

/// The known-defect list end to end, on `synthetic-f16` (`gpu-ub32`):
/// - On a device whose float GEMMs run on coopmat (`f16_coopmat` and `float_coopmat` both true), a
///   `conflicted op` refusal on prompt 1 matches
///   `synthetic-f16-gpu-ub32-tail-conflict` (`known, emulation-attention-gaps`)
///   with zero unexpected failures and zero stale defects, passing both `GateMode::Emulated` and
///   `forced::settle`.
/// - When that same coopmat run stops conflicting (the defect is fixed), staleness fails BOTH
///   `GateMode::Emulated` AND `forced::settle` in `GateMode::TableWithShadow`, naming the stale
///   entry.
/// - On a non-coopmat device (`f16_coopmat = false`) or a Metal-like run (`precision: None`), the
///   entry (scoped to coopmat devices with `float_coopmat` on) does not apply and is NOT flagged
///   stale.
#[test]
fn known_defects_excuse_matched_entries_and_fail_when_stale() {
    use infr_core::precision::{Act, Phase, PrecisionReport};
    use infr_cpu::emulation::Emulation;
    use infr_llama::tolerance::gate::{self, Comparison, GateMode, Verdict};
    use infr_llama::tolerance::shadow::ShadowRunStatus;

    let clean = forced::open_case("synthetic-f16").expect("synthetic-f16");
    let reference = forced::reference(&clean);
    let runs = [("gpu-ub32", Float)];

    let clean_report = f32_report();
    let conflicted_report = PrecisionReport::from_tags(
        &[
            linear_tag(Phase::Prefill, 0, Act::F32, "native_q4k"),
            linear_tag(Phase::Prefill, 0, Act::F16, "native_gemm_warp_f16"),
            linear_tag(Phase::Decode, 0, Act::F32, "native_q4k"),
        ],
        &[],
        &[],
    );

    // 1. Coopmat run with prompt 1 conflicted -> matches `synthetic-f16-gpu-ub32-tail-conflict`.
    let cmp_emu = Comparison {
        key: "synthetic-f16",
        table: "synthetic-f16",
        reference: &reference,
        test: &clean,
        on: infr_llama::seam::ForcedOn::CpuReference,
        emulated: true,
        gate_mode: GateMode::Emulated,
        switched: infr_llama::tolerance::switch_over::SWITCHED_DEVICES,
    };
    let mut matched_log = String::new();
    let eval_matched = gate::evaluate_with_emulation(
        &cmp_emu,
        &runs,
        |_, _, _, _| {},
        |pi, _, g| {
            g.f16_coopmat = true;
            g.float_coopmat = true;
            g.precision = Some(if pi == 1 {
                conflicted_report.clone()
            } else {
                clean_report.clone()
            });
        },
        |rep| {
            if rep.conflicts().next().is_some() {
                Emulation::from_report(rep)
            } else {
                f32_emulation()
            }
        },
        &mut |ev| matched_log.push_str(&ev.to_string()),
    )
    .expect("matched evaluation ran");
    assert!(
        eval_matched.failures.is_empty(),
        "matched known defect must not fail GateMode::Emulated: {:?}",
        eval_matched.failures
    );
    let s = eval_matched.runs[0]
        .shadow
        .as_ref()
        .expect("shadow outcome");
    assert_eq!(s.status, ShadowRunStatus::KnownDefect);
    assert_eq!(s.known_defects.matched_known.len(), 1);
    assert!(s.known_defects.unexpected_failures.is_empty());
    assert!(s.known_defects.stale_defects.is_empty());
    assert!(
        matched_log
            .contains("known, emulation-attention-gaps (synthetic-f16-gpu-ub32-tail-conflict)"),
        "{matched_log}"
    );
    let verdict_ok = Verdict {
        forced: eval_matched,
        greedy: Default::default(),
    };
    assert!(!settle_fails(&verdict_ok));

    // 2. Coopmat run where prompt 1 NO LONGER conflicts -> stale defect fails both
    //    `GateMode::Emulated` and `forced::settle` in `GateMode::TableWithShadow`.
    let mut stale_log = String::new();
    let eval_stale_emu = gate::evaluate_with_emulation(
        &cmp_emu,
        &runs,
        |_, _, _, _| {},
        |_, _, g| {
            g.f16_coopmat = true;
            g.float_coopmat = true;
            g.precision = Some(clean_report.clone());
        },
        |_| f32_emulation(),
        &mut |ev| stale_log.push_str(&ev.to_string()),
    )
    .expect("stale emulated evaluation ran");
    assert!(
        eval_stale_emu
            .failures
            .iter()
            .any(|f| f.contains("synthetic-f16-gpu-ub32-tail-conflict")),
        "fixed coopmat run must fail staleness in GateMode::Emulated: {:?}",
        eval_stale_emu.failures
    );
    assert!(stale_log.contains("STALE:"), "{stale_log}");

    let cmp_shadow = Comparison {
        gate_mode: GateMode::TableWithShadow,
        ..cmp_emu
    };
    let eval_stale_shadow = gate::evaluate_with_emulation(
        &cmp_shadow,
        &runs,
        |_, _, _, _| {},
        |_, _, g| {
            g.f16_coopmat = true;
            g.float_coopmat = true;
            g.precision = Some(clean_report.clone());
        },
        |_| f32_emulation(),
        &mut |_| {},
    )
    .expect("stale shadow evaluation ran");
    let verdict_stale = Verdict {
        forced: eval_stale_shadow,
        greedy: Default::default(),
    };
    let panic_msg = settle_panic(&verdict_stale).expect("stale defect must fail settle");
    assert!(
        panic_msg.contains("synthetic-f16-gpu-ub32-tail-conflict"),
        "{panic_msg}"
    );

    // 3. Non-coopmat (`f16_coopmat = false`) and Metal (`precision: None`) runs are NOT stale.
    let eval_nocoopmat = gate::evaluate_with_emulation(
        &cmp_emu,
        &runs,
        |_, _, _, _| {},
        |_, _, g| {
            g.f16_coopmat = false;
            g.precision = Some(clean_report.clone());
        },
        |_| f32_emulation(),
        &mut |_| {},
    )
    .expect("no-coopmat evaluation ran");
    assert!(
        eval_nocoopmat.failures.is_empty(),
        "CoopmatOnly defect must not be stale on NoCoopmat: {:?}",
        eval_nocoopmat.failures
    );

    let eval_metal = gate::evaluate_with_emulation(
        &cmp_shadow,
        &runs,
        |_, _, _, _| {},
        |_, _, g| {
            g.f16_coopmat = true;
            g.float_coopmat = true;
            g.precision = None;
        },
        Emulation::from_report,
        &mut |_| {},
    )
    .expect("metal evaluation ran");
    let verdict_metal = Verdict {
        forced: eval_metal,
        greedy: Default::default(),
    };
    assert!(verdict_metal.stale_known_defects().is_empty());
    assert!(!settle_fails(&verdict_metal));
}

/// `ForcedOn` names Metal on every OS; without the backend a run on it says why it fails.
#[cfg(not(target_os = "macos"))]
#[test]
fn a_metal_run_off_macos_is_an_error() {
    let case = forced::open_case("synthetic-f32").expect("synthetic model");
    let head = infr_llama::seam::PrefillHead::All;
    let run = case.model.forced_logits(
        infr_llama::seam::ForcedOn::Metal,
        |_| {},
        &case.prompts[0],
        1,
        head,
        None,
        |_, _| 0,
    );
    let err = run
        .map(|_| ())
        .expect_err("no Metal backend here")
        .to_string();
    assert!(err.contains("runs on macOS only"), "{err}");
}

/// A card as a forced run reports it: architecture bucket, driver, PCI device id and whether it
/// is integrated.
#[derive(Clone, Copy, Debug)]
struct Card(&'static str, &'static str, u32, bool);

// The two candidate cards, two others of their buckets (Arc Alchemist and a GTX 1650), and one of
// another vendor.
const XE1_CARD: Card = Card("IntelXe1", "INTEL_OPEN_SOURCE_MESA", 0xa721, true);
const MX550_CARD: Card = Card("NvidiaPreTuring", "NVIDIA_PROPRIETARY", 0x1f9f, false);
const ARC_CARD: Card = Card("IntelXe1", "INTEL_OPEN_SOURCE_MESA", 0x56a0, false);
const GTX_1650_CARD: Card = Card("NvidiaPreTuring", "NVIDIA_PROPRIETARY", 0x1f82, false);
const RDNA3_CARD: Card = Card("AmdRdna3", "MESA_RADV", 0x744c, false);

/// One evaluation, under `gate_mode`, of the clean synthetic llama's `gpu` run on the CPU, held to
/// `table`'s rows and known defects, as `card` without cooperative matrices and with the int8 dot:
/// prompt `pi` reports `report(pi)`, and the emulation is `f32`, or the report's own refusal where
/// the report has a conflict.
fn shadow_verdict_on(
    gate_mode: infr_llama::tolerance::gate::GateMode,
    table: &str,
    card: Card,
    report: impl Fn(usize) -> infr_core::precision::PrecisionReport,
) -> infr_llama::tolerance::gate::Verdict {
    shadow_verdict_through(None, gate_mode, table, card, report)
}

/// [`shadow_verdict_on`] with every CPU reference run served through `cache` when one is given.
fn shadow_verdict_through(
    cache: Option<&infr_llama::tolerance::oracle::RefCache>,
    gate_mode: infr_llama::tolerance::gate::GateMode,
    table: &str,
    card: Card,
    report: impl Fn(usize) -> infr_core::precision::PrecisionReport,
) -> infr_llama::tolerance::gate::Verdict {
    use infr_cpu::emulation::{ActEmu, Emulation, LinearEmu};
    use infr_llama::tolerance::gate::{self, Comparison, Reference, Verdict};

    let clean = forced::open_case("synthetic-f32").expect("synthetic model");
    let reference = match cache {
        None => forced::reference(&clean),
        Some(cache) => Reference::cached(&clean, cache).expect("a cached reference"),
    };
    let cmp = Comparison {
        key: table,
        table,
        reference: &reference,
        test: &clean,
        on: infr_llama::seam::ForcedOn::CpuReference,
        emulated: true,
        gate_mode,
        switched: infr_llama::tolerance::switch_over::CANDIDATE_DEVICES,
    };
    let forced = gate::evaluate_with_emulation(
        &cmp,
        &[("gpu", Float)],
        |_, _, _, _| {},
        |pi, _, g| {
            on_card(g, card);
            g.precision = Some(report(pi));
        },
        |rep| {
            if rep.conflicts().next().is_some() {
                Emulation::from_report(rep)
            } else {
                Ok(Emulation::uniform(
                    LinearEmu {
                        act: ActEmu::None,
                        weight: infr_core::precision::Round::None,
                        min: infr_core::precision::MinSum::None,
                    },
                    infr_core::precision::Round::None,
                ))
            }
        },
        &mut |_| {},
    )
    .expect("shadow evaluation ran");
    Verdict {
        forced,
        greedy: Default::default(),
    }
}

/// Make `g` a run of `card` without cooperative matrices and with the int8 dot.
fn on_card(g: &mut infr_llama::seam::ForcedLogits, card: Card) {
    let Card(arch, driver, device_id, integrated) = card;
    g.device_arch = Some(arch);
    g.device_driver = Some(driver.to_string());
    g.device_id = Some(device_id);
    g.device_integrated = Some(integrated);
    g.f16_coopmat = false;
    g.i8_dot = true;
}

/// A report of one prefill Linear per `(index, activation, kernel)` and an f32 decode Linear.
fn prefill_report(
    prefill: &[(u32, infr_core::precision::Act, &'static str)],
) -> infr_core::precision::PrecisionReport {
    use infr_core::precision::{Act, Phase, PrecisionReport};
    let mut tags: Vec<_> = prefill
        .iter()
        .map(|&(index, act, kernel)| linear_tag(Phase::Prefill, index, act, kernel))
        .collect();
    tags.push(linear_tag(Phase::Decode, 0, Act::F32, "native_q4k"));
    PrecisionReport::from_tags(&tags, &[], &[])
}

/// One `gpu` evaluation of the synthetic llama on `card` under `gate_mode`, every prompt
/// reporting [`mixed_linear_report`], the prefill rows of the prompts `over` names boosted past
/// the f32 bounds.
fn mixed_prefill_verdict(
    gate_mode: infr_llama::tolerance::gate::GateMode,
    card: Card,
    over: impl Fn(usize) -> bool,
) -> infr_llama::tolerance::gate::Verdict {
    let clean = forced::open_case("synthetic-f32").expect("synthetic model");
    let reference = forced::reference(&clean);
    switched::evaluate_as(
        card,
        "synthetic-f32",
        &reference,
        &clean,
        (true, gate_mode),
        |pi, g| {
            g.precision = Some(mixed_linear_report());
            if over(pi) {
                let rows = 0..g.prefill_rows;
                switched::boost_top_token(g, rows);
            }
        },
        |_| {
            Ok(switched::uniform_emulation(
                infr_cpu::emulation::ActEmu::None,
            ))
        },
    )
    .0
}

/// Whether `f` is the prefill's KL over the f32 bound.
fn over_the_f32_bound(f: &str) -> bool {
    f.contains("shadow: prefill [F32]: kl_max")
}

#[test]
fn a_mixed_phase_is_held_to_its_strictest_bound_on_a_switched_device() {
    use infr_llama::tolerance::gate::GateMode;
    for card in [XE1_CARD, MX550_CARD] {
        let inside = mixed_prefill_verdict(GateMode::TableWithShadow, card, |_| false);
        assert!(
            inside.forced.failures.is_empty(),
            "{card:?}: {:?}",
            inside.forced.failures
        );
        assert!(!settle_fails(&inside));
        let over = mixed_prefill_verdict(GateMode::TableWithShadow, card, |_| true);
        for list in [&over.forced.failures, &over.forced.bound_failures] {
            assert!(
                list.iter().any(|f| over_the_f32_bound(f)),
                "{card:?}: {list:?}"
            );
        }
        assert!(settle_fails(&over));
    }
}

#[test]
fn a_mixed_phases_shadow_failure_is_only_logged_on_an_unlisted_device() {
    use infr_llama::tolerance::gate::GateMode;
    for card in [RDNA3_CARD, ARC_CARD, GTX_1650_CARD] {
        let inside = mixed_prefill_verdict(GateMode::TableWithShadow, card, |_| false);
        assert!(inside.unexpected_shadow_failures().is_empty(), "{card:?}");
        assert!(inside.forced.failures.is_empty(), "{card:?}");
        assert!(!settle_fails(&inside));
        let over = mixed_prefill_verdict(GateMode::TableWithShadow, card, |_| true);
        assert!(
            over.unexpected_shadow_failures()
                .iter()
                .any(|f| over_the_f32_bound(f)),
            "{card:?}: the run is inside its bounds, so this shows nothing"
        );
        // The rows bind here and the boost is past them too; the shadow gate adds nothing.
        assert!(
            !over.forced.failures.iter().any(|f| f.contains("shadow")),
            "{card:?}: {:?}",
            over.forced.failures
        );
    }
}

#[test]
fn an_unexpected_emulation_refusal_fails_on_a_switched_device_outside_the_bounds() {
    use infr_core::precision::Act;
    let conflicted = || {
        prefill_report(&[
            (0, Act::F32, "native_q4k"),
            (0, Act::F16, "native_gemm_warp_q4k"),
        ])
    };
    assert!(
        conflicted().prefill.mixed(),
        "the refused phase is a mixed one"
    );
    let clean = || prefill_report(&[(0, Act::F32, "native_gemm_fma")]);
    let mode = infr_llama::tolerance::gate::GateMode::TableWithShadow;
    let verdict = shadow_verdict_on(mode, "synthetic-f32", XE1_CARD, |pi| {
        if pi == 0 { conflicted() } else { clean() }
    });
    let refused = |list: &[String]| list.iter().any(|f| f.contains("not emulated"));
    assert!(
        refused(&verdict.forced.failures),
        "{:?}",
        verdict.forced.failures
    );
    assert!(
        verdict.forced.bound_failures.is_empty(),
        "{:?}",
        verdict.forced.bound_failures
    );
    assert!(settle_fails(&verdict));
}

/// The emulated gate already fails a switched device's run, so nothing is carried twice.
#[test]
fn the_emulated_gate_lists_a_switched_devices_mixed_phase_once() {
    use infr_llama::tolerance::gate::GateMode;
    let verdict = mixed_prefill_verdict(GateMode::Emulated, XE1_CARD, |pi| pi == 0);
    for list in [&verdict.forced.failures, &verdict.forced.bound_failures] {
        let over = list.iter().filter(|f| over_the_f32_bound(f)).count();
        assert_eq!(over, 1, "{list:?}");
    }
}

/// A decode mixing f32 and int8 Linears.
fn mixed_decode_report() -> infr_core::precision::PrecisionReport {
    use infr_core::precision::{
        Act, Int8Block, Int8Quant, Int8Variant, Phase, PrecisionReport, QRound, ScaleType,
    };
    let int8 = Act::Int8 {
        quant: Int8Quant {
            block: Int8Block::B32,
            variant: Int8Variant::Plain,
            scale: ScaleType::F16,
            rounding: QRound::TiesEven,
        },
        fused: false,
    };
    PrecisionReport::from_tags(
        &[
            linear_tag(Phase::Prefill, 0, Act::F32, "native_gemm_fma"),
            linear_tag(Phase::Decode, 0, Act::F32, "native_q4k"),
            linear_tag(Phase::Decode, 1, int8, "native_mmv_mrow_q4k"),
        ],
        &[],
        &[],
    )
}

/// What the switched list decides never reaches the CPU reference: a switched card's evaluation
/// asks the reference cache for the very entries an unswitched card's stored, the emulated
/// summation orders of the order floor included, and computes each to the same bits. The source
/// scan (`nothing_on_the_reference_path_names_an_excluded_module`) cannot show this of the lines
/// it pins.
#[test]
fn switching_a_card_changes_no_reference_the_evaluation_computes() {
    use infr_cpu::emulation::SumOrder;
    use infr_llama::tolerance::gate::{GateMode, PROMPTS};
    use infr_llama::tolerance::oracle::Mode;
    use std::collections::BTreeSet;

    let root = oracle::Root::new("switched-card");
    // The verdict, the cache's lookup lines and its entries.
    let evaluate = |card: Card, mode: Mode| {
        let (cache, lines) = oracle::open(&root, oracle::FP, mode);
        let verdict = shadow_verdict_through(
            Some(&cache),
            GateMode::TableWithShadow,
            "synthetic-f32",
            card,
            |_| mixed_linear_report(),
        );
        let lookups: Vec<String> = lines
            .lock()
            .unwrap()
            .iter()
            .filter(|l| l.starts_with("refcache "))
            .cloned()
            .collect();
        (verdict, lookups, cache.entries())
    };

    let (unswitched, stored, entries) = evaluate(ARC_CARD, Mode::On);
    assert!(unswitched.failures().is_empty());
    assert!(unswitched.forced.runs[0].row_binds);
    assert!(
        stored.iter().all(|l| l.starts_with("refcache stored ")),
        "{stored:?}"
    );
    // One plain reference per prompt, and one emulated per prompt and summation order.
    let emulated = stored.iter().filter(|l| l.contains("emulated, ")).count();
    assert_eq!(emulated, PROMPTS.len() * SumOrder::ALL.len(), "{stored:?}");
    assert_eq!(entries.len(), PROMPTS.len() + emulated, "{stored:?}");

    let (switched, verified, after) = evaluate(XE1_CARD, Mode::Verify);
    assert!(
        !switched.forced.runs[0].row_binds,
        "the card was not switched, so this shows nothing"
    );
    assert_eq!(after, entries);
    assert!(
        verified.iter().all(|l| l.starts_with("refcache verified ")),
        "{verified:?}"
    );
    let looked_up: BTreeSet<String> = verified
        .iter()
        .filter_map(|l| l.split_whitespace().nth(2).map(str::to_string))
        .collect();
    let held: BTreeSet<String> = entries
        .iter()
        .filter_map(|p| p.file_name())
        .map(|n| n.to_string_lossy().into_owned())
        .collect();
    assert_eq!(looked_up, held);
}

/// The deep case's host-memory check refuses a host without the room and admits one with it, on
/// a discrete device and more so on an integrated one, whose run holds a second copy.
#[test]
fn the_deep_host_check_refuses_a_host_without_the_room() {
    let mut case = forced::open_case("synthetic-f32").expect("synthetic model");
    case.prompts = vec![(0..4096).map(|i| (i % 64) as u32).collect()];
    let total = Some(64 << 30);
    // The least free memory the check admits, by bisection.
    let need = |integrated, emulates| {
        let ok = |a| forced::deep_host_verdict(&case, integrated, emulates, Some(a), total).is_ok();
        let (mut lo, mut hi) = (0u64, u64::MAX);
        // A check that admitted no memory at all, or refused all of it, could not go either way.
        assert!(
            ok(hi) && !ok(lo),
            "the check does not depend on the memory free"
        );
        while hi - lo > 1 {
            let mid = lo + (hi - lo) / 2;
            if ok(mid) {
                hi = mid;
            } else {
                lo = mid;
            }
        }
        hi
    };
    let (discrete, integrated) = (need(false, false), need(true, false));
    assert!(forced::deep_host_verdict(&case, false, false, None, total).is_err());
    // An emulated case holds a set of logit rows per summation order besides, and one for the run
    // in the declared order.
    let rows =
        (infr_llama::tolerance::gate::DEEP_TAIL + forced::N_DECODE) * case.model.config().vocab * 4;
    assert_eq!(
        need(false, true) - discrete,
        ((infr_cpu::emulation::SumOrder::ALL.len() + 1) * rows) as u64
    );
    assert!(
        integrated > discrete,
        "an integrated device needs no more: {integrated} against {discrete}"
    );
}

/// The deep case's text is the frozen one: a byte changed, or a checkout that turned its line
/// ends into CRLF, makes it another prompt than the one its rows were measured on.
#[test]
fn the_deep_text_is_the_frozen_one() {
    use sha2::{Digest, Sha256};
    let text = forced::DEEP_TEXT;
    assert!(!text.contains('\r'), "the deep text has CR line ends");
    let digest: String = Sha256::digest(text.as_bytes())
        .iter()
        .map(|b| format!("{b:02x}"))
        .collect();
    assert_eq!(
        digest,
        infr_llama::tolerance::gate::DEEP_TEXT_SHA256,
        "the deep text changed"
    );
}

/// `forced::gate_deep_depth` keeps `gate::DEEP_DEPTH` when `INFR_TOL_DEPTH` is unset, honours a
/// positive token count when set, and rejects zero or non-numeric values naming the variable and
/// offending value; `forced::parse_tol_depth` agrees on the `Option<usize>` form `forced::measure`
/// uses.
#[test]
fn the_deep_gate_depth_honours_infr_tol_depth() {
    use infr_llama::tolerance::gate::DEEP_DEPTH;
    assert_eq!(forced::gate_deep_depth(None), Ok(DEEP_DEPTH));
    assert_eq!(forced::parse_tol_depth(None), Ok(None));

    for (raw, want) in [
        ("4096", 4096),
        ("8192", 8192),
        ("16384", 16384),
        ("32768", 32768),
    ] {
        assert_eq!(forced::gate_deep_depth(Some(raw)), Ok(want), "{raw}");
        assert_eq!(forced::parse_tol_depth(Some(raw)), Ok(Some(want)), "{raw}");
    }

    for bad in ["0", "00", "", " ", " 4096 ", "-1", "bogus"] {
        let e = forced::gate_deep_depth(Some(bad))
            .expect_err(&format!("expected INFR_TOL_DEPTH={bad:?} to be rejected"));
        assert!(
            e.contains("INFR_TOL_DEPTH") && e.contains(bad),
            "bad={bad:?}: {e}"
        );
        let m = forced::parse_tol_depth(Some(bad))
            .expect_err(&format!("expected parse_tol_depth({bad:?}) to fail"));
        assert_eq!(m, e);
    }
}

/// `forced::gate_deep` reads `INFR_TOL_DEPTH` from the environment before touching any model or
/// GPU: a malformed value fails inside `gate_deep` naming the variable rather than being ignored.
#[test]
fn gate_deep_reads_infr_tol_depth_from_the_environment() {
    const SELF: &str = "gate_deep_reads_infr_tol_depth_from_the_environment";
    const SENTINEL: &str = "bogus-depth-probe";
    if std::env::var("INFR_TOL_DEPTH").as_deref() == Ok(SENTINEL) {
        forced::gate_deep("no-such-model", &mut forced::NotScored::default());
        return;
    }
    let mut cmd = child::test_child(&[SELF, "--exact", "--nocapture"]);
    cmd.env("INFR_TOL_DEPTH", SENTINEL);
    let out = cmd.output().expect("spawn child test");
    let stdout = String::from_utf8_lossy(&out.stdout);
    let stderr = String::from_utf8_lossy(&out.stderr);
    assert!(
        stdout.contains("running 1 test"),
        "child filter {SELF} did not run exactly 1 test:\nstdout:\n{stdout}\nstderr:\n{stderr}"
    );
    assert!(
        !out.status.success(),
        "expected child to panic on bad INFR_TOL_DEPTH:\nstdout:\n{stdout}\nstderr:\n{stderr}"
    );
    let combined = format!("{stdout}\n{stderr}");
    assert!(
        combined.contains("INFR_TOL_DEPTH") && combined.contains(SENTINEL),
        "expected gate_deep to reject INFR_TOL_DEPTH={SENTINEL:?}, got:\n{combined}"
    );
}

/// `forced::parse_tol_deep_emulate` defaults to `false` when `INFR_TOL_DEEP_EMULATE` is unset,
/// reads the words every boolean variable takes, and rejects any other value naming the variable
/// and offending value.
#[test]
fn the_deep_gate_emulate_flag_honours_infr_tol_deep_emulate() {
    assert_eq!(forced::parse_tol_deep_emulate(None), Ok(false));
    for off in ["", "0", "false", "off", "no", "FALSE"] {
        assert_eq!(
            forced::parse_tol_deep_emulate(Some(off)),
            Ok(false),
            "{off}"
        );
    }
    for on in ["1", "true", "on", "yes", "TRUE"] {
        assert_eq!(forced::parse_tol_deep_emulate(Some(on)), Ok(true), "{on}");
    }
    for bad in [" ", " 1 ", "2", "enabled", "bogus"] {
        let e = forced::parse_tol_deep_emulate(Some(bad)).expect_err(&format!(
            "expected INFR_TOL_DEEP_EMULATE={bad:?} to be rejected"
        ));
        assert!(
            e.contains("INFR_TOL_DEEP_EMULATE") && e.contains(bad),
            "bad={bad:?}: {e}"
        );
    }
}

/// `forced::gate_deep` reads `INFR_TOL_DEEP_EMULATE` from the environment before touching any
/// model or GPU: a malformed value fails inside `gate_deep` naming the variable rather than being
/// ignored.
#[test]
fn gate_deep_reads_infr_tol_deep_emulate_from_the_environment() {
    const SELF: &str = "gate_deep_reads_infr_tol_deep_emulate_from_the_environment";
    const SENTINEL: &str = "bogus-deep-emulate-probe";
    if std::env::var("INFR_TOL_DEEP_EMULATE").as_deref() == Ok(SENTINEL) {
        forced::gate_deep("no-such-model", &mut forced::NotScored::default());
        return;
    }
    let mut cmd = child::test_child(&[SELF, "--exact", "--nocapture"]);
    cmd.env_remove("INFR_TOL_DEPTH")
        .env("INFR_TOL_DEEP_EMULATE", SENTINEL);
    let out = cmd.output().expect("spawn child test");
    let stdout = String::from_utf8_lossy(&out.stdout);
    let stderr = String::from_utf8_lossy(&out.stderr);
    assert!(
        stdout.contains("running 1 test"),
        "child filter {SELF} did not run exactly 1 test:\nstdout:\n{stdout}\nstderr:\n{stderr}"
    );
    assert!(
        !out.status.success(),
        "expected child to panic on bad INFR_TOL_DEEP_EMULATE:\nstdout:\n{stdout}\nstderr:\n{stderr}"
    );
    let combined = format!("{stdout}\n{stderr}");
    assert!(
        combined.contains("INFR_TOL_DEEP_EMULATE") && combined.contains(SENTINEL),
        "expected gate_deep to reject INFR_TOL_DEEP_EMULATE={SENTINEL:?}, got:\n{combined}"
    );
}

/// A case that stops emulating a prompt loses its shadow verdict, so the list is held here:
/// every model of the gate but GLM-4.7-Flash is emulated on all its prompts, and GLM alone has
/// a prompt beside the gate's, which is the one it emulates.
#[test]
fn only_glm_has_a_prompt_of_its_own_and_emulates_only_it() {
    use infr_llama::tolerance::gate::{EmulatedPrompts, PROMPTS};

    let synthetics = [
        "synthetic-f32",
        "synthetic-f16",
        forced::SYNTHETIC_MOE,
        forced::SYNTHETIC_MOE_MIXED,
        forced::SYNTHETIC_MLA,
    ];
    let keys = forced::MODELS
        .iter()
        .map(|&(key, ..)| key)
        .chain(forced::DIR_MODELS.iter().map(|m| m.key))
        .chain(synthetics);
    let mut restricted = Vec::new();
    let mut extended = Vec::new();
    for key in keys {
        if let EmulatedPrompts::Only { indices, .. } = forced::emulated_prompts_of(key) {
            restricted.push((key, indices));
        }
        if !forced::extra_prompts_of(key).is_empty() {
            extended.push((key, forced::extra_prompts_of(key).len()));
        }
    }
    assert_eq!(restricted, [("glm47-flash-q2k", &[PROMPTS.len()][..])]);
    assert_eq!(extended, [("glm47-flash-q2k", 1)]);
    // A case opened without its model is not one the lists above speak for.
    for key in synthetics {
        let case = forced::open_case(key).expect("synthetic model");
        assert_eq!(case.emulated_prompts, EmulatedPrompts::All, "{key}");
    }
    // What the lists say is what a case of the model gets, shown on a model that is here.
    let mut case = forced::open_case("synthetic-f32").expect("synthetic model");
    let had = case.prompts.len();
    assert_eq!(had, PROMPTS.len());
    forced::hold_to_gate("glm47-flash-q2k", &mut case);
    assert_eq!(case.prompts.len(), had + 1);
    let left_out: Vec<bool> = (0..case.prompts.len())
        .map(|pi| case.emulated_prompts.left_out(pi).is_some())
        .collect();
    assert_eq!(left_out, [true, true, true, false]);
}

/// The list's indices are into a case's own prompts, so a case whose prompts are replaced (a
/// deep case) or cut down (a measurement of some of them) drops the list.
#[test]
fn a_case_with_other_prompts_drops_the_list_of_emulated_ones() {
    use infr_llama::tolerance::gate::EmulatedPrompts;

    let mut case = forced::open_case("synthetic-f32").expect("synthetic model");
    case.emulated_prompts = EmulatedPrompts::Only {
        indices: &[1],
        why: "",
    };
    let measured = forced::measure_reference_case(&case, &[2]);
    assert_eq!(measured.emulated_prompts, EmulatedPrompts::All);
    forced::make_deep(&mut case, 1);
    assert_eq!(case.emulated_prompts, EmulatedPrompts::All);
}

/// A prompt a case leaves out of its emulation is scored against the rows as before, has no
/// shadow verdict, neither a pass nor a refusal, and is said to be left out.
#[test]
fn a_prompt_left_out_of_the_emulation_has_no_shadow_verdict() {
    use infr_llama::tolerance::gate::{self, Comparison, EmulatedPrompts, GateMode};
    use infr_llama::tolerance::shadow::ShadowRunStatus;

    let mut clean = forced::open_case("synthetic-f32").expect("synthetic model");
    clean.emulated_prompts = EmulatedPrompts::Only {
        indices: &[1, 2],
        why: "the reason given",
    };
    let reference = forced::reference(&clean);
    let report = f32_report();
    let cmp = Comparison {
        key: "synthetic-f32",
        table: "synthetic-f32",
        reference: &reference,
        test: &clean,
        on: infr_llama::seam::ForcedOn::CpuReference,
        emulated: true,
        gate_mode: GateMode::TableWithShadow,
        switched: infr_llama::tolerance::switch_over::SWITCHED_DEVICES,
    };
    let mut log = String::new();
    let eval = gate::evaluate_with_emulation(
        &cmp,
        &[("gpu", Float)],
        |_, _, _, _| {},
        |_, _, g| g.precision = Some(report.clone()),
        |_| f32_emulation(),
        &mut |ev| log.push_str(&ev.to_string()),
    )
    .expect("evaluation");
    assert!(eval.failures.is_empty(), "{:?}", eval.failures);
    let run = &eval.runs[0];
    assert_eq!(run.prompts.iter().flatten().count(), clean.prompts.len());
    assert_eq!(run.emulated.iter().map(|e| e.0).collect::<Vec<_>>(), [1, 2]);
    let shadow = run.shadow.as_ref().expect("shadow outcome");
    assert_eq!(
        shadow.prompts.iter().map(|p| p.0).collect::<Vec<_>>(),
        [1, 2]
    );
    assert_eq!(shadow.status, ShadowRunStatus::Pass, "{shadow:?}");
    assert_eq!(log.matches("shadow: PASS").count(), 2, "{log}");
    assert!(!log.contains("NOT_EMULATED"), "{log}");
    let n = clean.prompts[0].len();
    let line = format!("prompt 0 ({n} tokens), shadow: LEFT_OUT (the reason given)");
    assert!(log.contains(&line), "{line}: {log}");
    let noted = format!("synthetic-f32 prompt 0 ({n} tokens): not emulated");
    assert!(
        eval.not_exercised.iter().any(|l| l.starts_with(&noted)),
        "{noted}: {:?}",
        eval.not_exercised
    );
}

/// Under the emulated gate a prompt left out would be held to nothing, so the case is refused:
/// by the evaluation, and by the gate before it computes any reference.
#[test]
fn an_emulated_gate_refuses_a_case_that_leaves_prompts_out() {
    use infr_llama::tolerance::gate::{self, Comparison, EmulatedPrompts, GateMode};

    const SAID: &str = "synthetic-f32: the case emulates only prompts [1, 2] (the reason given), \
                        and under the emulated gate";
    let clean = forced::open_case("synthetic-f32").expect("synthetic model");
    let only = |indices| EmulatedPrompts::Only {
        indices,
        why: "the reason given",
    };
    let mut restricted = forced::reference_case(&clean);
    restricted.emulated_prompts = only(&[1, 2]);
    let reference = gate::Reference::new(&restricted).expect("reference");
    let cmp = Comparison {
        key: "synthetic-f32",
        table: "synthetic-f32",
        reference: &reference,
        test: &clean,
        on: infr_llama::seam::ForcedOn::CpuReference,
        emulated: true,
        gate_mode: GateMode::Emulated,
        switched: infr_llama::tolerance::switch_over::SWITCHED_DEVICES,
    };
    let runs = [("gpu", Float)];
    let refused = gate::evaluate_with_emulation(
        &cmp,
        &runs,
        |_, _, _, _| panic!("no run is made of a refused case"),
        |_, _, _| {},
        |_| f32_emulation(),
        &mut |_| {},
    )
    .map(|_| ())
    .expect_err("an emulated gate took a case that leaves a prompt out");
    assert!(refused.to_string().starts_with(SAID), "{refused:#}");

    // The gate itself, its model under test loaded with YaRN: a qwen3, an arch that takes it,
    // and the refusal reads nothing else of that model. The reference case also names a prompt
    // it does not have, which its reference refuses, so only a refusal made ahead of the
    // reference says what is asserted here.
    let file = infr_testkit::gguf::TempGguf::write("yarn-refusal", &oracle::synthetic_qwen3());
    let mut yarn = forced::reference_case(&clean);
    let mut config = forced::env_cfg();
    config.rope.scaling = infr_core::config::RopeScaling::Yarn;
    config.rope.scale = Some(4.0);
    config.rope.yarn_orig_ctx = Some(128);
    yarn.model = infr_llama::SeamModel::load_with(file.path(), None, std::sync::Arc::new(config))
        .expect("load under YaRN");
    // A saved run's device half refuses it too, before it asks the device anything.
    let live = gate::Live {
        model: &yarn.model,
        on: infr_llama::seam::ForcedOn::CpuReference,
    };
    let refused = gate::ask_on(&live, "synthetic-f32", &reference, &yarn, &runs)
        .expect_err("the device was asked for a case that leaves prompts out under YaRN");
    assert!(refused.to_string().starts_with(SAID), "{refused:#}");

    restricted.emulated_prompts = only(&[9]);
    let refused = gate::check(
        "synthetic-f32",
        "synthetic-f32",
        &restricted,
        &yarn,
        &runs,
        &mut |_| {},
    )
    .map(|_| ())
    .expect_err("the gate took a case that leaves prompts out under YaRN");
    assert!(
        refused
            .to_string()
            .starts_with("synthetic-f32: the case emulates only prompts [9]"),
        "{refused:#}"
    );
}

/// When a deep case opts into `deep_emulate`, `evaluate_with_emulation` runs the shadow verdict
/// with known-defect checking kept off (`KNOWN_DEFECTS` stays scoped to short prompts), and
/// under `GateMode::Emulated` still surfaces shadow bound/mixed failures instead of dropping them.
#[test]
fn deep_emulated_gating_evaluates_shadow_bounds_without_known_defects() {
    use infr_cpu::emulation::Emulation;
    use infr_llama::tolerance::gate::{self, Comparison, GateMode};
    use infr_llama::tolerance::shadow::ShadowRunStatus;

    let mut clean = forced::open_case("synthetic-f32").expect("synthetic model");
    clean.prompts = vec![clean.prompts[2].clone()];
    clean.tail = Some(32);
    clean.deep_emulate = true;
    let reference = forced::reference(&clean);
    // Use a `(table, config, RunEnv)` pair (gemma-3-1b, `gpu`, the Raphael iGPU under RADV, not
    // switched over) that has an applicable short-prompt `KNOWN_DEFECTS` entry
    // (`gemma3-1b-gpu-int8-prefill-top1-rdna2`), so asserting `stale_defects.is_empty()` is
    // non-vacuous: turning `check_known` on for deep cases would flag it as stale.
    const TABLE: &str = "gemma-3-1b-it-Q4_K_M.gguf";
    let runs = [("gpu", Float)];
    let device_env = infr_llama::tolerance::known_defects::RunEnv {
        has_i8_dot: true,
        arch: Some("AmdRdna2"),
        driver: Some("MESA_RADV".into()),
        integrated: Some(true),
        float_coopmat: true,
        quant_coopmat: true,
        ..Default::default()
    };
    // Every field `RunEnv::from_forced` reads, so the runs report the device the guard checks.
    let device = |g: &mut infr_llama::seam::ForcedLogits| {
        g.f16_coopmat = device_env.has_f16_coopmat;
        g.float_coopmat = device_env.float_coopmat;
        g.quant_coopmat = device_env.quant_coopmat;
        g.coopmat_fresh_acc = device_env.coopmat_fresh_acc;
        g.i8_dot = device_env.has_i8_dot;
        g.device_arch = device_env.arch;
        g.device_driver.clone_from(&device_env.driver);
        g.device_integrated = device_env.integrated;
        g.device_id = device_env.device_id;
    };
    assert!(
        infr_llama::tolerance::known_defects::KNOWN_DEFECTS
            .iter()
            .any(|d| d.model == TABLE && d.config == runs[0].0 && d.scope.matches(&device_env)),
        "no short-prompt KNOWN_DEFECTS entry applies to {TABLE} {}: the stale check is vacuous",
        runs[0].0
    );

    let clean_f32_report = f32_report();
    let mixed_report = mixed_linear_report();

    // 1. TableWithShadow on a deep case with deep_emulate=true: runs emulation and logs shadow
    //    verdict (Pass on clean f32), with known-defect matching kept off (so the applicable
    //    short-prompt entry is NOT flagged stale).
    let cmp_shadow = Comparison {
        key: "synthetic-deep",
        table: TABLE,
        reference: &reference,
        test: &clean,
        on: infr_llama::seam::ForcedOn::CpuReference,
        emulated: true,
        gate_mode: GateMode::TableWithShadow,
        switched: infr_llama::tolerance::switch_over::SWITCHED_DEVICES,
    };
    let mut log_shadow = String::new();
    let eval_shadow = gate::evaluate_with_emulation(
        &cmp_shadow,
        &runs,
        |_, _, _, _| {},
        |_, _, g| {
            device(g);
            g.precision = Some(clean_f32_report.clone());
        },
        |_| f32_emulation(),
        &mut |ev| log_shadow.push_str(&ev.to_string()),
    )
    .expect("deep TableWithShadow evaluation");
    assert!(
        eval_shadow.failures.is_empty(),
        "{:?}",
        eval_shadow.failures
    );
    let shadow = eval_shadow.runs[0].shadow.as_ref().expect("shadow outcome");
    assert_eq!(shadow.emulated_prompts, 1);
    assert_eq!(shadow.status, ShadowRunStatus::Pass);
    assert!(shadow.known_defects.matched_known.is_empty());
    assert!(shadow.known_defects.stale_defects.is_empty());
    assert!(log_shadow.contains("shadow: PASS"), "{log_shadow}");

    // 2. GateMode::Emulated on a deep case with deep_emulate=true: a shadow failure (a mixed
    //    prefill over its bound) must fail Evaluation::failures even though known-defect matching
    //    is off.
    let cmp_emu = Comparison {
        gate_mode: GateMode::Emulated,
        ..cmp_shadow
    };
    let eval_emu_fail = gate::evaluate_with_emulation(
        &cmp_emu,
        &runs,
        |_, _, _, _| {},
        |_, _, g| {
            device(g);
            g.precision = Some(mixed_report.clone());
            let rows = 0..g.positions.len();
            switched::boost_top_token(g, rows);
        },
        |_| f32_emulation(),
        &mut |_| {},
    )
    .expect("deep Emulated evaluation");
    assert!(
        eval_emu_fail
            .bound_failures
            .iter()
            .any(|f| f.contains("[F32]: kl_max")),
        "deep GateMode::Emulated must surface shadow failures: {:?}",
        eval_emu_fail.bound_failures
    );
    assert_eq!(
        eval_emu_fail.runs[0].shadow.as_ref().unwrap().status,
        ShadowRunStatus::Fail
    );

    // 3. GateMode::Emulated with deep_emulate=true and a refused table_builder: `!deep_skipped`
    //    must fail Evaluation::failures when no prompt could be emulated.
    let eval_emu_refused = gate::evaluate_with_emulation(
        &cmp_emu,
        &runs,
        |_, _, _, _| {},
        |_, _, g| {
            device(g);
            g.precision = Some(clean_f32_report.clone());
        },
        Emulation::from_report,
        &mut |_| {},
    )
    .expect("deep Emulated refused evaluation");
    assert!(
        eval_emu_refused
            .failures
            .iter()
            .any(|f| f.contains("no prompt could be emulated under emulated gating")),
        "deep GateMode::Emulated with deep_emulate=true must fail on refused emulation: {:?}",
        eval_emu_refused.failures
    );

    // 4. GateMode::Emulated with deep_emulate=false (default): `deep_skipped` passes with
    //    `not_exercised` and `ShadowRunStatus::NotEmulated`.
    let mut skipped_case = forced::open_case("synthetic-f32").expect("synthetic model");
    skipped_case.prompts = vec![skipped_case.prompts[2].clone()];
    skipped_case.tail = Some(32);
    assert!(!skipped_case.deep_emulate);
    let skipped_ref = forced::reference(&skipped_case);
    let cmp_emu_skipped = Comparison {
        reference: &skipped_ref,
        test: &skipped_case,
        ..cmp_emu
    };
    let eval_emu_skipped = gate::evaluate_with_emulation(
        &cmp_emu_skipped,
        &runs,
        |_, _, _, _| {},
        |_, _, g| {
            device(g);
            g.precision = Some(clean_f32_report.clone());
        },
        |_| panic!("table_builder must not run when deep_emulate is false"),
        &mut |_| {},
    )
    .expect("deep Emulated default-skipped evaluation");
    assert!(
        eval_emu_skipped.failures.is_empty(),
        "default deep GateMode::Emulated must not fail when skipped: {:?}",
        eval_emu_skipped.failures
    );
    assert!(
        eval_emu_skipped
            .not_exercised
            .iter()
            .any(|n| n.contains("not emulated under emulated gating")),
        "expected not_exercised note: {:?}",
        eval_emu_skipped.not_exercised
    );
    assert_eq!(
        eval_emu_skipped.runs[0].shadow.as_ref().unwrap().status,
        ShadowRunStatus::NotEmulated
    );
}

/// A measurement, not a gate: CPU production and every Vulkan configuration against the CPU
/// reference on the models named in `INFR_TOL_MODELS` (keys of [`forced::MODELS`]), printed as one
/// line per pair and phase (see [`forced::measure`]).
#[test]
#[ignore = "measurement: needs cached models and a Vulkan GPU"]
fn measure_gpu_tolerance() {
    let Ok(keys) = std::env::var("INFR_TOL_MODELS") else {
        eprintln!("skip: INFR_TOL_MODELS unset");
        return;
    };
    for key in keys.split(',') {
        steps::measure(key);
    }
}

use infr_llama::tolerance::PathClass::Float;

/// The red path, in the normal test job: a synthetic model with one projection's weights scaled
/// by [`RED_SCALE`], driven on the CPU reference against the unmodified model's CPU reference, must
/// fail the gate's evaluation, naming the limits it crossed; the unmodified model against itself
/// must pass it. CI runs this on every system, so a gate that cannot go red fails here.
///
/// How sensitive that is: on the CPU a 1.01 scale of the same tensor trips the gate and 1.008 and
/// below pass (measured in review), so [`RED_SCALE`] sits about twice the threshold above 1. The
/// green control is the reference against itself, a distance of exactly 0; it shows the
/// evaluation accepts a match, not that it tolerates legitimate noise (the GPU cases do that).
#[test]
fn tolerance_gate_goes_red_on_a_scaled_weight_cpu() {
    let clean = forced::open_case("synthetic-f32").expect("synthetic model");
    let scaled = forced::open_case_scaled("synthetic-f32", Some((RED_TENSOR, RED_SCALE)))
        .expect("synthetic model");
    let runs = [("gpu", Float)];
    let on = infr_llama::seam::ForcedOn::CpuReference;
    let green = forced::evaluate("synthetic-f32", &clean, &clean, on, &runs);
    assert!(green.is_empty(), "the clean model failed: {green:?}");
    let red = forced::evaluate("synthetic-f32", &clean, &scaled, on, &runs);
    eprintln!("the scaled model's failures:\n  {}", red.join("\n  "));
    assert!(
        red.iter().any(|f| f.contains("KL")),
        "a {RED_SCALE}x {RED_TENSOR} passed the gate: {red:?}"
    );
}

/// The verdict `infr tune check` prints is the evaluation's: on the same two CPU-reference cases
/// as [`tolerance_gate_goes_red_on_a_scaled_weight_cpu`], the clean model's run has a line per
/// limit and every one passes, and the scaled model's run has a failing KL line; either way a
/// run has a failing line exactly when the evaluation recorded a failure, and the measured value
/// of a failing line is on the wrong side of its bound.
#[test]
fn tolerance_checks_go_red_with_the_evaluation_cpu() {
    use infr_llama::tolerance::{Limit, gate};
    const TABLE: &str = "synthetic-f32";
    let clean = forced::open_case("synthetic-f32").expect("synthetic model");
    let scaled = forced::open_case_scaled("synthetic-f32", Some((RED_TENSOR, RED_SCALE)))
        .expect("synthetic model");
    let reference = forced::reference(&clean);
    let runs = gate::runs_for(TABLE).expect("the synthetic model's row");
    let evaluate = |test: &forced::Case| {
        let cmp = gate::Comparison {
            key: TABLE,
            table: TABLE,
            reference: &reference,
            test,
            on: infr_llama::seam::ForcedOn::CpuReference,
            emulated: false,
            gate_mode: gate::GateMode::TableWithShadow,
            switched: infr_llama::tolerance::switch_over::SWITCHED_DEVICES,
        };
        gate::evaluate_with(&cmp, &runs, |_, _, _, _| {}, &mut |_| {}).expect("the evaluation ran")
    };
    let green = evaluate(&clean);
    assert!(green.failures.is_empty(), "{:?}", green.failures);
    assert_eq!(green.runs.len(), runs.len());
    for run in &green.runs {
        let checks = run.checks();
        for phase in ["first", "prefill", "decode"] {
            for metric in ["kl_max", "kl_mean", "topk_cos_min", "logit_dev_max"] {
                assert!(
                    checks
                        .iter()
                        .any(|(p, c)| *p == phase && c.metric == metric),
                    "{}: no {phase} {metric} line",
                    run.name
                );
            }
        }
        assert!(checks.iter().any(|(_, c)| c.metric == "top1_scored"));
        let failing: Vec<_> = checks.iter().filter(|(_, c)| !c.pass).collect();
        assert!(failing.is_empty(), "{}: {failing:?}", run.name);
    }
    let red = evaluate(&scaled);
    assert!(!red.failures.is_empty(), "the scaled model passed");
    for run in &red.runs {
        let checks = run.checks();
        let failed = red
            .failures
            .iter()
            .any(|f| f.starts_with(&format!("{} ", run.name)));
        assert_eq!(
            checks.iter().any(|(_, c)| !c.pass),
            failed,
            "{}: its lines and the evaluation's failures disagree: {checks:?} / {:?}",
            run.name,
            red.failures
        );
        for (phase, c) in checks.iter().filter(|(_, c)| !c.pass) {
            let over = match c.limit {
                Limit::AtMost(b) => c.measured > b,
                Limit::AtLeast(b) => c.measured < b,
            };
            assert!(over, "{} {phase} {c:?} fails inside its bound", run.name);
        }
    }
    assert!(
        red.runs
            .iter()
            .flat_map(|r| r.checks())
            .any(|(_, c)| c.metric == "kl_max" && !c.pass),
        "no failing KL line: {:?}",
        red.failures
    );
}

/// The tensor the red-path tests scale, and by how much: one layer's FFN down projection, by 2%.
const RED_TENSOR: &str = "blk.1.ffn_down.weight";
const RED_SCALE: f32 = 1.02;

/// The red path on the GPU: the scaled synthetic model on the Vulkan seam, against the unmodified
/// model's CPU reference, must fail the gate.
#[test]
#[ignore = "requires a Vulkan GPU: run with --include-ignored on a GPU box"]
fn gpu_seam_tolerance_goes_red_on_a_scaled_weight() {
    if forced::step::left_to_the_run_step() {
        return;
    }
    let mut unscored = forced::NotScored::default();
    let _guard = forced::watchdog("the red-path case", forced::GATE_TIMEOUT);
    let clean = forced::open_case("synthetic-f32").expect("synthetic model");
    let scaled = forced::open_case_scaled("synthetic-f32", Some((RED_TENSOR, RED_SCALE)))
        .expect("synthetic model");
    if forced::open_backend().is_none() {
        unscored.skip("synthetic-f32", forced::Skip::no_device());
        return;
    }
    let on = infr_llama::seam::ForcedOn::Vulkan;
    let red = forced::evaluate("synthetic-f32", &clean, &scaled, on, &[("gpu", Float)]);
    eprintln!("the scaled model's failures:\n  {}", red.join("\n  "));
    // A switched card's KL failures are the shadow gate's, named `kl_max` / `kl_mean`.
    assert!(
        red.iter().any(|f| f.contains("KL") || f.contains("kl_m")),
        "a {RED_SCALE}x {RED_TENSOR} passed the gate on the GPU: {red:?}"
    );
}

/// The prefill head the harness adds is a vocabulary-wide GEMM production never runs; it must not
/// change anything else: the decode rows, which read the KV the prefill wrote, are bit-identical
/// with the head on every row, on each chunk's last row (`INFR_TOL_HEAD=last`), on a tail that
/// starts inside a chunk (the deep case's) and off.
/// The chunk height is forced to [`forced::SMALL_UBATCH`] so the prompt spans several chunks and
/// the first decode row follows a multi-chunk prefill.
#[test]
#[ignore = "requires a Vulkan GPU: run with --include-ignored on a GPU box"]
fn gpu_seam_tolerance_prefill_head_leaves_decode_unchanged() {
    if forced::step::left_to_the_run_step() {
        return;
    }
    use infr_llama::seam::{ForcedOn, PrefillHead};
    let mut unscored = forced::NotScored::default();
    let _guard = forced::watchdog("the prefill-head check", forced::GATE_TIMEOUT);
    let case = forced::open_case("synthetic-f32").expect("synthetic model");
    if forced::open_backend().is_none() {
        unscored.skip("synthetic-f32", forced::Skip::no_device());
        return;
    }
    let ids = &case.prompts[2];
    let r = forced::forced_reference(&case.model, ids, forced::N_DECODE);
    assert!(
        ids.len() > 2 * forced::SMALL_UBATCH,
        "the prompt must span several chunks"
    );
    let small_chunks =
        |c: &mut infr_llama::EngineConfig| c.device.ubatch = Some(forced::SMALL_UBATCH);
    // A tail head is held to a reference with the same tail (a forced run scores exactly the
    // reference's positions); the CPU reference's rows, and so its greedy tokens, are the same
    // whichever rows its head ran over.
    let tail = PrefillHead::From(ids.len() - 2 - forced::SMALL_UBATCH - forced::SMALL_UBATCH / 2);
    let r_tail = case
        .model
        .forced_logits(
            ForcedOn::CpuReference,
            |_| {},
            ids,
            forced::N_DECODE,
            tail,
            None,
            |_, row| forced::argmax(row),
        )
        .expect("the reference's tail run");
    assert_eq!(r_tail.seq, r.seq, "the tail reference fed other tokens");
    let decode = |head| {
        let reference = if head == tail { &r_tail } else { &r };
        let g = forced::forced_with(&case.model, ForcedOn::Vulkan, small_chunks, head, reference);
        let v = g.vocab;
        g.logits[g.prefill_rows * v..]
            .iter()
            .map(|x| x.to_bits())
            .collect::<Vec<_>>()
    };
    let without = decode(PrefillHead::Off);
    assert_eq!(without.len(), forced::N_DECODE * r.vocab);
    // Where two decodes first differ: (decode row, token), or None when bit-identical.
    let first_diff = |a: &[u32]| {
        (0..a.len())
            .find(|&i| a[i] != without[i])
            .map(|i| (i / r.vocab, i % r.vocab))
    };
    // A second run without the head first: if the decode itself is not run-to-run
    // deterministic on this device, that is what failed, not the head.
    let again = first_diff(&decode(PrefillHead::Off));
    assert!(
        again.is_none(),
        "two runs WITHOUT the prefill head differ (first at decode row, token {again:?}): the \
         GPU decode is not deterministic here"
    );
    for head in [PrefillHead::All, PrefillHead::LastOfChunk, tail] {
        let d = first_diff(&decode(head));
        assert!(
            d.is_none(),
            "the prefill head {head:?} changed the decode rows' bits (first at decode row, \
             token {d:?})"
        );
    }
}

/// What makes a kernel an int8-activation one, by its name: the dp4a `mmq` GEMMs, the int8
/// coopmat GEMMs (`i8cm`), the dp4a K-quant GEMMs, the activation quantizer, and the int8
/// GEMVs (`native_mmv_*`; the float GEMVs are `native_gemv_*` and `native_<dtype>*`). Typed by
/// hand from the kernel names: the Vulkan crate has no central list of int8-activation kernels,
/// so a new one named otherwise would pass unseen (docs/backlog/tolerance-gate-blind-spots.md).
const INT8_KERNEL_MARKERS: &[&str] = &["mmq", "i8", "dp4a", "quant_q8", "native_mmv"];

/// The Float class is int8-free: a Float run of a quantized model builds no int8-activation
/// kernel, while the shipped configuration on the same model does (so the check can fail), taken
/// with the packed int8 dot set on over a table row that turns it off (`forced::int8_on`). On a
/// device whose shipped run builds no int8 kernel either (the fp32 K-quant GEMV and GEMM on, no
/// coopmat), the check above could not fail; there the Float switches must change nothing, so the
/// two runs build the same kernels. Kernels are built lazily, when first recorded, so the built
/// set is a superset of what ran and the negative check is the conservative one.
#[test]
#[ignore = "needs Qwen3-0.6B Q4_K_M and a Vulkan GPU"]
fn gpu_seam_tolerance_float_runs_build_no_int8_kernel() {
    if forced::step::left_to_the_run_step() {
        return;
    }
    use infr_llama::seam::ForcedOn;
    let mut unscored = forced::NotScored::default();
    let _guard = forced::watchdog("the int8-free check", forced::GATE_TIMEOUT);
    let Some(case) = unscored.open("qwen3-0.6b") else {
        return;
    };
    if forced::open_backend().is_none() {
        unscored.skip("qwen3-0.6b", forced::Skip::no_device());
        return;
    }
    let r = forced::forced_reference(&case.model, &case.prompts[1], 4);
    let int8 = |k: &str| INT8_KERNEL_MARKERS.iter().any(|m| k.contains(m));
    let shipped = forced::forced(&case.model, ForcedOn::Vulkan, forced::int8_on, &r).kernels;
    let float = forced::forced(&case.model, ForcedOn::Vulkan, forced::vulkan_float, &r).kernels;
    eprintln!("shipped: {shipped:?}\nfloat: {float:?}");
    let bad: Vec<_> = float.iter().filter(|k| int8(k)).collect();
    assert!(bad.is_empty(), "the Float run built int8 kernels: {bad:?}");
    if !shipped.iter().any(|k| int8(k)) {
        eprintln!(
            "this device's shipped run builds no int8 kernel: the two classes run the same \
             kernels here, and the check above could not have failed"
        );
        assert_eq!(
            shipped, float,
            "the Float switches changed kernels on a device whose shipped run is int8-free"
        );
    }
}

/// The tuning parameter `mmv_mw.moe_float`, on as shipped, changes a routed-expert model's one-row
/// `Linear`s and nothing else: on ERNIE-4.5-21B-A3B the shipped run builds exactly the kernels
/// `gpu-dense-decode-float` (`mmv_mw.decode_int8` pinned off) builds and gives the same logits
/// bits; on Qwen3-0.6B (dense) it builds the kernels of `gpu-moe-decode-int8` (the parameter off)
/// and gives its bits. Whether this device runs int8 decode GEMVs at all is read off the dense
/// model's shipped run, which neither switch reaches: where it builds one, each model's
/// `gpu-moe-decode-int8` run must build one too and `gpu-dense-decode-float` must build other
/// kernels, so neither comparison passes by an edit doing nothing; where it builds none
/// (`gemv.kq_fma` on), the switches have nothing to turn off and the test asserts that they change
/// no kernel instead. Without either model, or with either unable to run on the device, the whole
/// test is skipped, saying so.
#[test]
#[ignore = "needs Qwen3-0.6B and ERNIE-4.5-21B-A3B Q4_K_M and a Vulkan GPU"]
fn gpu_seam_tolerance_moe_decode_float_reaches_moe_models_only() {
    if forced::step::left_to_the_run_step() {
        return;
    }
    use infr_llama::seam::{ForcedOn, PrefillHead};
    let mut unscored = forced::NotScored::default();
    let _guard = forced::watchdog("the MoE decode switch check", forced::GATE_TIMEOUT);
    let edit = |name: &str| {
        forced::DIAGNOSIS_CONFIGS
            .iter()
            .find(|c| c.name == name)
            .unwrap_or_else(|| panic!("no configuration {name}"))
            .edit
    };
    // Both models or neither: a run with one of them checks only half of the claim. A missing
    // model fails the test under `INFR_TEST_REQUIRE_MODELS` (`NotScored::open`).
    // The dense model first: its shipped run says whether this device has int8 decode GEMVs.
    let models = [("qwen3-0.6b", false), ("ernie-21b-moe", true)];
    let keys = models.map(|(key, _)| key);
    let loaded = unscored.all_cases(&keys, |unscored, key| {
        let case = unscored.open(key)?;
        unscored.resident_device(key, case.bytes)?;
        Some(case)
    });
    let Some(loaded) = loaded else {
        eprintln!("SKIPPED, the whole test: it needs both models on this device");
        return;
    };
    let cases: Vec<_> = models
        .into_iter()
        .zip(loaded)
        .map(|((key, moe), case)| (key, moe, case))
        .collect();
    let int8_gemv = |kernels: &[&str]| {
        kernels
            .iter()
            .any(|k| k.starts_with(INT8_DENSE_DECODE_GEMV))
    };
    let mut int8_decode = None;
    for (key, moe, case) in &cases {
        let (key, moe) = (*key, *moe);
        // The prompt, then its own first tokens forced: every run feeds the same sequence, and
        // a routed-expert model follows its own routers.
        let ids = &case.prompts[1];
        let run = |name: Option<&str>| {
            let g = case
                .model
                .forced_logits(
                    ForcedOn::Vulkan,
                    |c| match name {
                        Some(n) => edit(n)(c),
                        // The diagnosis configurations set the packed int8 dot on over a table
                        // row that turns it off (`forced::int8_on`); the shipped run compared
                        // with them does too.
                        None => forced::int8_on(c),
                    },
                    ids,
                    forced::N_DECODE,
                    PrefillHead::All,
                    None,
                    |s, _| ids[s % ids.len()],
                )
                .unwrap_or_else(|e| panic!("{key}: {e:#}"));
            let bits: Vec<u32> = g.logits.iter().map(|v| v.to_bits()).collect();
            (bits, g.kernels)
        };
        let shipped = run(None);
        let dense_float = run(Some("gpu-dense-decode-float"));
        let moe_int8 = run(Some("gpu-moe-decode-int8"));
        eprintln!(
            "{key}: shipped {:?}\n  dense decode float {:?}\n  MoE decode int8 {:?}",
            shipped.1, dense_float.1, moe_int8.1
        );
        if !moe {
            int8_decode = Some(int8_gemv(&shipped.1));
        }
        let int8_decode = int8_decode.expect("the dense model runs first");
        if int8_decode {
            assert!(
                int8_gemv(&moe_int8.1),
                "{key}: the parameter-off run built no int8 decode GEMV where the dense model's \
                 shipped run does: the off edit did not take effect"
            );
            assert_ne!(
                dense_float.1, moe_int8.1,
                "{key}: mmv_mw.decode_int8 = false changed no kernel, so this check cannot fail"
            );
        } else {
            // The fp32 decode GEMVs (`gemv.kq_fma`) already serve every one-row Linear here.
            eprintln!(
                "{key}: the dense model's shipped run builds no int8 decode GEMV on this device: \
                 `mmv_mw.decode_int8 = false` has nothing to turn off here, so it must change \
                 no kernel"
            );
            assert_eq!(
                dense_float.1, moe_int8.1,
                "{key}: mmv_mw.decode_int8 = false changed kernels on a run with no int8 dense \
                 decode GEMV"
            );
        }
        let want = if moe { &dense_float } else { &moe_int8 };
        assert_eq!(
            shipped.1, want.1,
            "{key}: mmv_mw.moe_float (shipped on) built other kernels"
        );
        assert!(
            shipped.0 == want.0,
            "{key}: mmv_mw.moe_float (shipped on) changed the logits bits"
        );
    }
}

/// The prefix every int8 GEMV build's name starts with (`native_mmv*`): the multi-warp
/// (`native_mmv_mw_*`) and multi-row (`native_mmv_mrow_*`, which RADV runs at one row) builds that
/// `mmv_mw.decode_int8 = false` moves off, and also the expert (`native_mmv_id_*`) and plain
/// `native_mmv*` builds, which it does not. A run with none of them has no int8 decode GEMV for the
/// switch to move. The same text is one of [`INT8_KERNEL_MARKERS`].
const INT8_DENSE_DECODE_GEMV: &str = "native_mmv";

/// What makes a kernel a cooperative-matrix prefill GEMM, by its name. Typed by hand, like
/// [`INT8_KERNEL_MARKERS`] and with the same gap: one named otherwise would pass unseen
/// (docs/backlog/tolerance-gate-blind-spots.md).
const COOPMAT_GEMM_MARKER: &str = "gemm_warp";

/// The FloatNoCoopmat class runs no cooperative-matrix prefill GEMM: such a run of gemma-3 builds
/// none, while the Float run on the same model does wherever the device has the tier (so the
/// check can fail there; on a device without it the two runs build the same kernels, which is
/// printed and is all that can be said).
#[test]
#[ignore = "needs gemma-3-1b-it Q4_K_M and a Vulkan GPU"]
fn gpu_seam_tolerance_nocoopmat_runs_build_no_coopmat_gemm() {
    if forced::step::left_to_the_run_step() {
        return;
    }
    use infr_llama::seam::ForcedOn;
    let mut unscored = forced::NotScored::default();
    let _guard = forced::watchdog("the coopmat-free check", forced::GATE_TIMEOUT);
    let Some(case) = unscored.open("gemma3-1b") else {
        return;
    };
    if unscored.resident_device("gemma3-1b", case.bytes).is_none() {
        return;
    }
    let r = forced::forced_reference(&case.model, &case.prompts[1], 4);
    let coopmat = |k: &str| k.contains(COOPMAT_GEMM_MARKER);
    let float = forced::forced(&case.model, ForcedOn::Vulkan, forced::vulkan_float, &r).kernels;
    let without = forced::forced(
        &case.model,
        ForcedOn::Vulkan,
        forced::vulkan_float_nocoopmat,
        &r,
    )
    .kernels;
    eprintln!("float: {float:?}\nwithout the tier: {without:?}");
    let bad: Vec<_> = without.iter().filter(|k| coopmat(k)).collect();
    assert!(
        bad.is_empty(),
        "the run with the cooperative-matrix tier off built its GEMMs: {bad:?}"
    );
    if float.iter().any(|k| coopmat(k)) {
        assert_ne!(float, without, "the tier's switch changed no kernel");
    } else {
        eprintln!(
            "this device's Float run builds no cooperative-matrix GEMM: the two classes run the \
             same kernels here, and the check above could not have failed"
        );
        assert_eq!(
            float, without,
            "the tier's switch changed kernels it does not name"
        );
    }
}

// ─── the precision report (`docs/testing/gpu-tolerance.md`, "The precision report") ──────────────

/// One forced run of `case` per prompt in `prompts`, on its own argmax for [`PRECISION_STEPS`]
/// decode steps, scoring the prefill rows the gate scores: the precision report merged over the
/// prompts, every kernel the runs built, and whether the backend had the 16x16x16 f16
/// cooperative-matrix tile
/// ([`ForcedLogits::f16_coopmat`](infr_llama::seam::ForcedLogits::f16_coopmat)).
fn precision_runs(
    case: &forced::Case,
    edit: impl Fn(&mut infr_llama::EngineConfig),
    prompts: &[usize],
) -> (
    infr_core::precision::PrecisionReport,
    Vec<&'static str>,
    bool,
) {
    use infr_llama::seam::ForcedOn;
    let mut report = infr_core::precision::PrecisionReport::default();
    let mut kernels = Vec::new();
    let mut f16_coopmat = false;
    for &pi in prompts {
        let ids = &case.prompts[pi];
        let g = case
            .model
            .forced_logits(
                ForcedOn::Vulkan,
                &edit,
                ids,
                PRECISION_STEPS,
                case.head(ids),
                None,
                |_, row| infr_llama::tolerance::gate::argmax(row),
            )
            .unwrap_or_else(|e| panic!("prompt {pi}: {e:#}"));
        f16_coopmat = g.f16_coopmat;
        report.merge(
            g.precision
                .as_ref()
                .expect("a Vulkan run reports its precision"),
        );
        for k in g.kernels {
            if !kernels.contains(&k) {
                kernels.push(k);
            }
        }
    }
    (report, kernels, f16_coopmat)
}

/// Decode steps of each [`precision_runs`] run: the report is a set, which the first steps fill.
const PRECISION_STEPS: usize = 4;

/// The short prompt (its prefill takes the multi-row GEMVs) and the long one (the tiled GEMMs).
const PRECISION_PROMPTS: &[usize] = &[0, 2];

/// `phase` ran a dispatch computing in int8.
fn int8_math(phase: &infr_core::precision::PhaseMath) -> bool {
    use infr_core::precision::MathClass;
    phase
        .linear
        .iter()
        .chain(&phase.attention)
        .any(|m| m.class() == MathClass::Int8)
}

/// Every dispatch of `report`'s Linear and attention ops was either tagged with a data type or
/// marked as doing no arithmetic, every such op had a tagged dispatch, every tagged dispatch's
/// declared precision agreed with what wrote its inputs, and both phases ran Linears and
/// attention: a report with a phase missing says nothing of it. A phase's Linears are those of
/// [`PhaseMath::linear`](infr_core::precision::PhaseMath::linear) or, over weights stored F32,
/// of [`PhaseMath::f32_weight`](infr_core::precision::PhaseMath::f32_weight).
fn assert_precision_complete(what: &str, report: &infr_core::precision::PrecisionReport) {
    let untagged: Vec<_> = report.untagged().collect();
    assert!(
        untagged.is_empty(),
        "{what}: ops ran a kernel that carried no data type: {untagged:?}"
    );
    let inconsistent: Vec<_> = report.inconsistent().collect();
    assert!(
        inconsistent.is_empty(),
        "{what}: declared precisions disagree with their inputs: {inconsistent:#?}"
    );
    for (phase, p) in [("prefill", &report.prefill), ("decode", &report.decode)] {
        assert!(
            !(p.linear.is_empty() && p.f32_weight.is_empty()) && !p.attention.is_empty(),
            "{what}: the {phase} phase reports no Linear or no attention: {p}"
        );
    }
}

/// A report whose two phases both filed `linear` and `f32_weight` Linears, and one attention.
fn phase_report(
    linear: &[infr_core::precision::Math],
    f32_weight: &[&'static str],
) -> infr_core::precision::PrecisionReport {
    use infr_core::precision::{Math, PhaseMath, PrecisionReport};
    let phase = PhaseMath {
        linear: linear.to_vec(),
        f32_weight: f32_weight.to_vec(),
        attention: vec![Math::F32],
        ..Default::default()
    };
    PrecisionReport {
        prefill: phase.clone(),
        decode: phase,
        ..Default::default()
    }
}

/// A phase whose Linears all read F32 weights files them apart, and is complete all the same.
#[test]
fn precision_complete_takes_linears_over_stored_or_f32_weights() {
    use infr_core::precision::Math;
    assert_precision_complete("stored", &phase_report(&[Math::F32], &[]));
    assert_precision_complete("f32 weights", &phase_report(&[], &["native_gemm_fma"]));
}

#[test]
#[should_panic(expected = "the prefill phase reports no Linear or no attention")]
fn precision_complete_refuses_a_phase_with_no_linear() {
    assert_precision_complete("no linear", &phase_report(&[], &[]));
}

#[test]
#[should_panic(expected = "the decode phase reports no Linear or no attention")]
fn precision_complete_refuses_a_phase_with_no_attention() {
    let mut report = phase_report(&[], &["native_gemm_fma"]);
    report.decode.attention.clear();
    assert_precision_complete("no attention", &report);
}

/// The precision report says what a run computed in, and holds against the kernels it built: on
/// Qwen3-0.6B a Float run computes in no int8 data type in either phase, the shipped run does
/// wherever it built an int8-activation kernel and does not where it built none, and no Linear or
/// attention op of either goes untagged. Taken with the packed int8 dot set on over a table row
/// that turns it off (`forced::int8_on`), as the int8-free kernel check is.
#[test]
#[ignore = "needs Qwen3-0.6B Q4_K_M and a Vulkan GPU"]
fn gpu_seam_tolerance_precision_float_runs_compute_in_no_int8() {
    if forced::step::left_to_the_run_step() {
        return;
    }
    let mut unscored = forced::NotScored::default();
    let _guard = forced::watchdog("the precision float check", forced::GATE_TIMEOUT);
    let Some(case) = unscored.open("qwen3-0.6b") else {
        return;
    };
    let Some(device) = unscored.resident_device("qwen3-0.6b", case.bytes) else {
        return;
    };
    let int8_kernel = |k: &&str| INT8_KERNEL_MARKERS.iter().any(|m| k.contains(m));
    let (shipped, shipped_k, _) = precision_runs(&case, forced::int8_on, PRECISION_PROMPTS);
    let (float, float_k, _) = precision_runs(
        &case,
        |c| {
            forced::int8_on(c);
            forced::gpu_config_edit("gpu-float")(c);
        },
        PRECISION_PROMPTS,
    );
    eprintln!("{device}\nshipped:\n{shipped}\nfloat:\n{float}");
    assert_precision_complete("shipped", &shipped);
    assert_precision_complete("float", &float);
    for (phase, p) in [("prefill", &float.prefill), ("decode", &float.decode)] {
        assert!(
            !int8_math(p),
            "the Float run's {phase} computed in int8: {p}"
        );
    }
    let built = shipped_k.iter().any(int8_kernel);
    let reported = int8_math(&shipped.prefill) || int8_math(&shipped.decode);
    assert_eq!(
        reported,
        built,
        "the shipped run {} an int8-activation kernel and its report {} int8: the tags and the \
         kernels disagree",
        if built { "built" } else { "built no" },
        if reported { "has" } else { "has no" },
    );
    assert!(
        !float_k.iter().any(int8_kernel),
        "the Float run built int8 kernels"
    );
    if !built {
        eprintln!(
            "this device's shipped run builds no int8 kernel: the shipped report could not show \
             int8 here"
        );
    }
}

/// The F16-operand tag follows the cooperative-matrix tier: on gemma-3-1b the FloatNoCoopmat run
/// reports no F16-operand dispatch in either phase, while the Float run does on a device with the
/// tier (its prefill GEMMs), so the check can fail there; on a device without it the two report
/// the same data types, which is printed and is all that can be said.
#[test]
#[ignore = "needs gemma-3-1b-it Q4_K_M and a Vulkan GPU"]
fn gpu_seam_tolerance_precision_nocoopmat_reports_no_f16_operand() {
    if forced::step::left_to_the_run_step() {
        return;
    }
    use infr_core::precision::{MathClass, PhaseMath};
    let mut unscored = forced::NotScored::default();
    let _guard = forced::watchdog("the precision coopmat check", forced::GATE_TIMEOUT);
    let Some(case) = unscored.open("gemma3-1b") else {
        return;
    };
    let Some(device) = unscored.resident_device("gemma3-1b", case.bytes) else {
        return;
    };
    let f16 = |p: &PhaseMath| {
        p.linear
            .iter()
            .chain(&p.attention)
            .any(|m| m.class() == MathClass::F16Operand)
    };
    let edit = |name: &'static str| {
        move |c: &mut infr_llama::EngineConfig| forced::gpu_config_edit(name)(c)
    };
    let (float, ..) = precision_runs(&case, edit("gpu-float"), PRECISION_PROMPTS);
    let (without, ..) = precision_runs(&case, edit("gpu-float-nocoopmat"), PRECISION_PROMPTS);
    eprintln!("{device}\nfloat:\n{float}\nwithout the tier:\n{without}");
    assert_precision_complete("float", &float);
    assert_precision_complete("without the tier", &without);
    for (phase, p) in [("prefill", &without.prefill), ("decode", &without.decode)] {
        assert!(
            !f16(p),
            "the run with the cooperative-matrix tier off computed in f16 operands in its \
             {phase}: {p}"
        );
    }
    if f16(&float.prefill) || f16(&float.decode) {
        assert_ne!(float, without, "the tier's switch changed no data type");
    } else {
        eprintln!(
            "this device's Float run reports no F16-operand dispatch: the check above could not \
             have failed here"
        );
        assert_eq!(
            (&float.prefill.linear, &float.decode.linear),
            (&without.prefill.linear, &without.decode.linear),
            "the tier's switch changed the Linears' data types on a device without the tier"
        );
    }
}

/// A configuration known to mix data types in a phase reports it: gemma-3-1b with the fp32 K-quant
/// decode GEMV forced on (`gemv.kq_fma`) runs its K-quant decode Linears on the fp32 GEMVs while
/// its Q5_0 Linears, whose rows are not whole K-quant superblocks, keep the int8 GEMV, so its
/// decode is mixed, with both classes among the decode Linears' data types. Skipped with a printed
/// line on a device whose decode runs no int8 kernel at all.
#[test]
#[ignore = "needs gemma-3-1b-it Q4_K_M and a Vulkan GPU"]
fn gpu_seam_tolerance_precision_reports_a_mixed_decode() {
    if forced::step::left_to_the_run_step() {
        return;
    }
    use infr_core::precision::MathClass;
    let mut unscored = forced::NotScored::default();
    let _guard = forced::watchdog("the precision mixed check", forced::GATE_TIMEOUT);
    let Some(case) = unscored.open("gemma3-1b") else {
        return;
    };
    let Some(device) = unscored.resident_device("gemma3-1b", case.bytes) else {
        return;
    };
    let (r, ..) = precision_runs(
        &case,
        |c| {
            forced::int8_on(c);
            c.kernels.vulkan.tune.pin("gemv.kq_fma", "true");
        },
        &[1],
    );
    eprintln!("{device}, gemv.kq_fma forced on:\n{r}");
    assert_precision_complete("gemv.kq_fma", &r);
    assert!(
        !r.decode.linear.is_empty(),
        "no quantized Linear: {}",
        r.decode
    );
    if !int8_math(&r.decode) {
        eprintln!("skip: this device's decode runs no int8 kernel, so nothing mixes with f32");
        unscored.record(
            "gemma3-1b",
            Some(&device),
            "this device's decode runs no int8 kernel",
        );
        return;
    }
    let classes: Vec<MathClass> = r.decode.linear.iter().map(|m| m.class()).collect();
    assert!(
        classes.contains(&MathClass::F32) && classes.contains(&MathClass::Int8),
        "the decode Linears are not int8 and f32: {}",
        r.decode
    );
    assert!(r.decode.mixed(), "a mixed decode is not reported mixed");
    assert!(r.mixed());
}

/// An f32 router does not make a phase mixed. On a real routed-expert model
/// (`Qwen3-30B-A3B-Q4_K_M`), whose layers each ship an f32 router (`ffn_gate_inp.weight`) beside
/// Q4_K/Q6_K dense projections and expert banks, with cooperative matrices masked (`no_coopmat`,
/// so the dense projections take int8 MMQ alongside the experts rather than f16 cooperative-matrix
/// tiles), the batched prefill of prompt 2 runs every dense Linear and expert in int8 and every
/// router on the router-marked f32 GEMV (`OpRole::Router`), reporting `router F32` and
/// `mixed == false` with zero conflicts.
#[test]
#[ignore = "needs Qwen3-30B-A3B Q4_K_M and a Vulkan GPU"]
fn gpu_seam_tolerance_precision_router_is_not_mixed() {
    if forced::step::left_to_the_run_step() {
        return;
    }
    use infr_core::precision::{Math, MathClass};
    let mut unscored = forced::NotScored::default();
    let _guard = forced::watchdog("the precision router check", forced::GATE_TIMEOUT);
    let Some(case) = unscored.open("qwen3-30b-moe") else {
        return;
    };
    let Some(device) = unscored.resident_device("qwen3-30b-moe", case.bytes) else {
        return;
    };
    let (r, ..) = precision_runs(
        &case,
        |c| {
            forced::int8_on(c);
            c.kernels.vulkan.coopmat = false;
        },
        &[2],
    );
    eprintln!("{device}, Qwen3-30B-A3B prompt 2 (no_coopmat):\n{r}");
    assert_precision_complete("qwen3-30b-moe", &r);
    assert!(
        r.conflicts().next().is_none(),
        "unexpected conflicts: {:?}",
        r.conflicts().collect::<Vec<_>>()
    );
    assert_eq!(r.prefill.router, vec![Math::F32], "{}", r.prefill);
    assert_eq!(r.decode.router, vec![Math::F32], "{}", r.decode);
    assert!(
        !r.prefill.linear.is_empty(),
        "no quantized Linear: {}",
        r.prefill
    );
    if int8_math(&r.prefill) {
        assert!(
            r.prefill
                .linear
                .iter()
                .all(|m| m.class() == MathClass::Int8),
            "prefill Linears are not all int8: {}",
            r.prefill
        );
        assert!(
            !r.prefill.mixed(),
            "int8 prefill with an f32 router must not report mixed: {}",
            r.prefill
        );
    }
}

/// A KV cache short of the deep flash floor (`attn_flash.min_kv_deep`) keeps the rows its session
/// asked for, so a prefill chunk that ends within a coopmat tile of the context's end reads past
/// the cache and takes the split-K partial, whose scores and probabilities are f32. Padded to the
/// 256-row tile (`Backend::kv_row_align` on every context, as 0dd0ad6a had it) the same chunk
/// fits the f16 three-pass coopmat tier and the synthetic f32 model's prefill reports f16
/// operands in its attention, which its `synthetic-f32` row (scored against f32 attention) does
/// not admit. Prompt 2 is 180 tokens, whose 256-row tile read needs more rows than its context.
///
/// The absence of an `attn_qk` kernel says something only where the device has the f16
/// cooperative-matrix tile, so there the same prompt is run again with every context padded
/// (`attn_flash.min_kv_deep` = 0), which must build one: without that the absence could not fail.
/// A device without the tile checks the f32 attention alone and says so.
#[test]
#[ignore = "requires a Vulkan GPU: run with --include-ignored on a GPU box"]
fn a_context_short_of_the_deep_floor_keeps_its_prefill_tail_on_f32_attention() {
    if forced::step::left_to_the_run_step() {
        return;
    }
    use infr_core::precision::MathClass;
    let _guard = forced::watchdog("the short-context attention check", forced::GATE_TIMEOUT);
    let case = forced::open_case("synthetic-f32").expect("synthetic model");
    assert_eq!(
        case.prompts[2].len(),
        180,
        "the prompt the check reasons about"
    );
    let (report, kernels, f16_coopmat) =
        precision_runs(&case, forced::gpu_config_edit("gpu"), &[2]);
    assert_precision_complete("synthetic-f32 prompt 2", &report);
    eprintln!("{report}");
    assert!(
        !kernels.iter().any(|k| k.starts_with("attn_qk")),
        "the prefill tail ran the f16 coopmat attention: {kernels:?}"
    );
    assert!(
        report
            .prefill
            .attention
            .iter()
            .all(|m| m.class() == MathClass::F32),
        "the prefill's attention is not f32: {}",
        report.prefill
    );
    if !f16_coopmat {
        eprintln!(
            "checked: the prefill's attention is f32. NOT checked: that padding short contexts \
             would bring the f16 coopmat attention back, since this device (or its configuration) \
             has no 16x16x16 f16 cooperative-matrix tile, so no run of it can build an attn_qk \
             kernel"
        );
        return;
    }
    let edit = forced::gpu_config_edit("gpu");
    let (_, padded, _) = precision_runs(
        &case,
        |c| {
            edit(c);
            c.kernels.vulkan.tune.pin("attn_flash.min_kv_deep", "0");
        },
        &[2],
    );
    assert!(
        padded.iter().any(|k| k.starts_with("attn_qk")),
        "with every context padded the prefill built no f16 coopmat attention, so its absence \
         above shows nothing: {padded:?}"
    );
}

/// A measurement, not a gate: the precision report of every configuration the gate runs
/// ([`infr_llama::tolerance::gate::runs_for`]) on the models named in `INFR_PRECISION_MODELS`
/// (keys of [`forced::MODELS`]), over every prompt of the model's case, one block per
/// configuration.
#[test]
#[ignore = "measurement: needs cached models and a Vulkan GPU"]
fn measure_precision() {
    if forced::step::left_to_the_run_step() {
        return;
    }
    let Ok(keys) = std::env::var("INFR_PRECISION_MODELS") else {
        eprintln!("skip: INFR_PRECISION_MODELS unset");
        return;
    };
    for key in keys.split(',') {
        let Some(case) = forced::open_or_skip(key) else {
            continue;
        };
        let Some(device) = forced::resident_device_for(key, case.bytes) else {
            continue;
        };
        let table = forced::table_name(key);
        let runs = infr_llama::tolerance::gate::runs_for(table)
            .unwrap_or_else(|| panic!("{table} has no row"));
        let prompts: Vec<usize> = (0..case.prompts.len()).collect();
        for (name, class) in runs {
            let (r, ..) = precision_runs(&case, forced::gpu_config_edit(name), &prompts);
            eprintln!("PRECISION {key} on {device}: {name} ({class:?})\n{r}");
        }
    }
}

#[test]
#[ignore = "requires a Vulkan GPU: run with --include-ignored on a GPU box"]
fn gpu_seam_tolerance_synthetic_f32() {
    steps::gate("synthetic-f32");
}

#[test]
#[ignore = "requires a Vulkan GPU: run with --include-ignored on a GPU box"]
fn gpu_seam_tolerance_synthetic_f16() {
    steps::gate("synthetic-f16");
}

/// The synthetic routed-expert model, forced along the reference's expert selections, on the
/// replayed and on the static per-token decode; its own selections are held to the row's routing
/// near tie. It takes no batched prefill, so only its decode rows are scored.
#[test]
#[ignore = "requires a Vulkan GPU: run with --include-ignored on a GPU box"]
fn gpu_seam_tolerance_synthetic_moe() {
    steps::gate(forced::SYNTHETIC_MOE);
}

/// The synthetic latent-attention model, with GLM-4.7-Flash's widths, against its rows.
#[test]
#[ignore = "requires a Vulkan GPU"]
fn gpu_seam_tolerance_synthetic_mla() {
    steps::gate(forced::SYNTHETIC_MLA);
}

/// What a forced run reads back as a router's own selection is the selection its expert layer
/// runs on when left to itself, and running on a supplied selection is the same arithmetic: a
/// Vulkan run left on its own routers, and the same run forced along the selections that run
/// read back, give the same logits bit for bit and read back the same selections, on the
/// replayed and on the static decode. (`Op::MoeRoute` repeats the router dispatch of the
/// `Op::MoeFfn` lowering; this fails when the two part.) The control: with one of those
/// selections replaced by an expert the router did not pick, at the first decode position, the
/// run's bits must change, or the supplied selection is not what ran.
#[test]
#[ignore = "requires a Vulkan GPU: run with --include-ignored on a GPU box"]
fn gpu_seam_tolerance_own_routing_is_the_selection_it_runs() {
    if forced::step::left_to_the_run_step() {
        return;
    }
    use infr_llama::seam::{ForcedOn, PrefillHead};
    let mut unscored = forced::NotScored::default();
    let _guard = forced::watchdog("the own-routing check", forced::GATE_TIMEOUT);
    let case = forced::open_case(forced::SYNTHETIC_MOE).expect("synthetic model");
    if forced::open_backend().is_none() {
        unscored.skip(forced::SYNTHETIC_MOE, forced::Skip::no_device());
        return;
    }
    let r = forced::forced_reference(&case.model, &case.prompts[2], forced::N_DECODE);
    let bits = |g: &infr_llama::seam::ForcedLogits| {
        g.logits.iter().map(|x| x.to_bits()).collect::<Vec<_>>()
    };
    let runs = infr_llama::tolerance::gate::runs_for(forced::SYNTHETIC_MOE).expect("its row");
    for (name, _) in runs {
        let edit = forced::gpu_config_edit(name);
        let run = |route| {
            forced::forced_along(
                &case.model,
                ForcedOn::Vulkan,
                edit,
                PrefillHead::All,
                &r,
                route,
            )
        };
        let own = run(None);
        let routing = own.routing.as_ref().expect("a routed model's routing");
        let again = run(Some(routing));
        assert!(
            bits(&again) == bits(&own),
            "{name}: forced along its own selections, the run's logits changed"
        );
        assert_eq!(again.routing, own.routing, "{name}: its selections moved");
        let mut other = routing.clone();
        let at = r.positions[r.prefill_rows] * other.layers.len() * other.n_used;
        let picked = other.ids[at..at + other.n_used].to_vec();
        other.ids[at] = (0..other.n_expert as u32)
            .find(|e| !picked.contains(e))
            .expect("more experts than a token uses");
        assert!(
            bits(&run(Some(&other))) != bits(&own),
            "{name}: forced along another selection, the run's logits did not change"
        );
    }
}

/// Paging moves expert weights; it does not change the arithmetic. On every run of the synthetic
/// MoE's rows, a production greedy generation with every expert layer paged (`paging.cache` set,
/// which pages the experts whatever room the device has) samples the resident generation's tokens
/// and leaves the same KV behind: the step after it gives the same logits bit for bit, as the
/// greedy check demands of a generation against the per-token path. The control: a paged model is
/// never replayed, so the paged generation made no decode recording and the resident one made its
/// one, and a generation that silently stayed resident cannot pass for a paged one. A run whose
/// own configuration turns the replay off (`kernels.vulkan.replay = false`) leaves the control
/// nothing to tell the two apart by, so it is left out; the static decode is held to the replayed
/// one by `gpu_seam_tolerance_static_decode_is_the_replayed_bits`. A card short of room pages a
/// model on its own, so while the two paths differed a model's output moved with the device's
/// headroom.
#[test]
#[ignore = "requires a Vulkan GPU: run with --include-ignored on a GPU box"]
fn gpu_seam_tolerance_paged_experts_are_the_resident_bits() {
    if forced::step::left_to_the_run_step() {
        return;
    }
    paged_experts_are_the_resident_bits(forced::SYNTHETIC_MOE);
}

/// The same with a layer one of whose expert banks the load rewrites: that layer stays resident as
/// a whole while the other pages.
#[test]
#[ignore = "requires a Vulkan GPU: run with --include-ignored on a GPU box"]
fn gpu_seam_tolerance_paged_experts_beside_a_rewritten_bank_are_the_resident_bits() {
    if forced::step::left_to_the_run_step() {
        return;
    }
    paged_experts_are_the_resident_bits(forced::SYNTHETIC_MOE_MIXED);
}

/// The model of `key` generates the same bits with its experts paged as resident, on every run of
/// the synthetic MoE's rows.
fn paged_experts_are_the_resident_bits(key: &str) {
    let mut unscored = forced::NotScored::default();
    let _guard = forced::watchdog("the paged-experts check", forced::GATE_TIMEOUT);
    let case = forced::open_case(key).expect("synthetic model");
    if forced::open_backend().is_none() {
        unscored.skip(key, forced::Skip::no_device());
        return;
    }
    let prompt = &case.prompts[2];
    let (expert_layers, rewritten) = expert_layers_of(&if key == forced::SYNTHETIC_MOE_MIXED {
        forced::synthetic_moe_mixed()
    } else {
        forced::synthetic_moe()
    });
    let runs = infr_llama::tolerance::gate::runs_for(forced::SYNTHETIC_MOE).expect("its row");
    for (name, _) in runs {
        let edit = forced::gpu_config_edit(name);
        let mut probe = (**case.model.engine_config()).clone();
        edit(&mut probe);
        if !probe.kernels.vulkan.replay {
            continue;
        }
        let generate = |paged: bool| {
            case.model
                .greedy_tail_vulkan(
                    |c: &mut infr_llama::EngineConfig| {
                        edit(c);
                        if paged {
                            c.kernels
                                .vulkan
                                .tune
                                .pin("memory.placement", "device_local");
                            c.paging.cache = Some(infr_core::SizeSpec::Bytes(PAGED_CACHE));
                        }
                    },
                    prompt,
                    forced::N_DECODE,
                )
                .unwrap_or_else(|e| panic!("{name}, paged {paged}: {e:#}"))
        };
        let resident = generate(false);
        if resident.recordings == 0 {
            // No recording without paging.cache: the device paged the model on its own (a card
            // whose MoE expert budget leaves the experts no room), so there is no resident run
            // here to hold the paged one to. A resident decode that stopped replaying for another
            // reason fails the gate's greedy check, which counts recordings, on every other device.
            eprintln!(
                "skip: {name}: the resident generation made no decode recording; this device \
                 pages the synthetic MoE without paging.cache"
            );
            unscored.record(
                &format!("{key} run {name}"),
                forced::device_name().as_deref(),
                "the resident generation made no decode recording",
            );
            continue;
        }
        let paged = generate(true);
        assert_eq!(
            (resident.paged_layers, paged.paged_layers),
            (0, expert_layers - rewritten),
            "{name}: the layers the pager served, resident and paged"
        );
        assert_eq!(
            (resident.recordings, paged.recordings),
            (1, 0),
            "{name}: the resident generation must replay one recording and the paged one none"
        );
        assert_eq!(
            paged.ids, resident.ids,
            "{name}: paging changed the sampled tokens"
        );
        let differ = paged
            .row
            .iter()
            .zip(&resident.row)
            .filter(|(a, b)| a.to_bits() != b.to_bits())
            .count();
        assert!(
            differ == 0,
            "{name}: after a paged generation the next step's logits differ from the resident \
             one's at {differ} of {} tokens",
            paged.row.len()
        );
    }
}

/// How many layers of `model` have expert banks, and how many of those have one in `I2S`.
fn expert_layers_of(model: &infr_testkit::gguf::SyntheticModel) -> (usize, usize) {
    use infr_testkit::gguf::Fill;
    let layers = |rewritten_only: bool| {
        model
            .tensors
            .iter()
            .filter(|t| t.name.contains("_exps"))
            .filter(|t| !rewritten_only || matches!(t.fill, Fill::Quant(infr_core::DType::I2S)))
            .filter_map(|t| t.name.split('.').nth(1))
            .collect::<std::collections::BTreeSet<_>>()
            .len()
    };
    (layers(false), layers(true))
}

/// The decode's bits do not depend on which path ran it. On the synthetic MoE and the synthetic
/// dense model, a forced run on the static per-token decode (`kernels.vulkan.replay` off) gives the
/// replayed decode's logits bit for bit at every position: a decode the replay could serve takes
/// the replay's own lowering when it runs statically. The control: the replayed run built the
/// replay's position advance (`params_advance`) and the static run did not, so each ran its own
/// path.
#[test]
#[ignore = "requires a Vulkan GPU: run with --include-ignored on a GPU box"]
fn gpu_seam_tolerance_static_decode_is_the_replayed_bits() {
    if forced::step::left_to_the_run_step() {
        return;
    }
    use infr_llama::seam::{ForcedOn, PrefillHead};
    let mut unscored = forced::NotScored::default();
    let _guard = forced::watchdog("the static-decode check", forced::GATE_TIMEOUT);
    let keys = [forced::SYNTHETIC_MOE, "synthetic-f32"];
    if forced::open_backend().is_none() {
        for key in keys {
            unscored.skip(key, forced::Skip::no_device());
        }
        return;
    }
    for key in keys {
        let case = forced::open_case(key).expect("synthetic model");
        let r = forced::forced_reference(&case.model, &case.prompts[2], forced::N_DECODE);
        let run = |static_decode: bool| {
            forced::forced_along(
                &case.model,
                ForcedOn::Vulkan,
                |c: &mut infr_llama::EngineConfig| {
                    forced::gpu_config_edit("gpu")(c);
                    c.kernels.vulkan.replay = !static_decode;
                },
                PrefillHead::All,
                &r,
                r.routing.as_ref(),
            )
        };
        let (replayed, stat) = (run(false), run(true));
        let advance = |g: &infr_llama::seam::ForcedLogits| g.kernels.contains(&"params_advance");
        assert!(
            advance(&replayed) && !advance(&stat),
            "{key}: the replayed run must advance its params on the device and the static run not"
        );
        let differ = replayed
            .logits
            .iter()
            .zip(&stat.logits)
            .filter(|(a, b)| a.to_bits() != b.to_bits())
            .count();
        assert!(
            differ == 0,
            "{key}: the static decode changed {differ} of {} logits from the replayed one",
            replayed.logits.len()
        );
    }
}

/// The paged-experts check's pager budget: far more than the synthetic MoE's experts, so the
/// pager holds them all and the check compares arithmetic, not eviction.
const PAGED_CACHE: u64 = 64 << 20;

#[test]
#[ignore = "needs Qwen3-0.6B Q4_K_M and a Vulkan GPU"]
fn gpu_seam_tolerance_qwen3() {
    steps::gate("qwen3-0.6b");
}

#[test]
#[ignore = "needs Qwen3-1.7B Q4_K_M and a Vulkan GPU"]
fn gpu_seam_tolerance_qwen3_1_7b() {
    steps::gate("qwen3-1.7b");
}

#[test]
#[ignore = "needs gemma-3-1b-it Q4_K_M and a Vulkan GPU"]
fn gpu_seam_tolerance_gemma3() {
    steps::gate("gemma3-1b");
}

#[test]
#[ignore = "needs Qwen3.5-0.8B Q4_K_M and a Vulkan GPU"]
fn gpu_seam_tolerance_qwen35() {
    steps::gate("qwen35-0.8b");
}

#[test]
#[ignore = "needs Ternary-Bonsai-2-2B Q2_0 and a Vulkan GPU"]
fn gpu_seam_tolerance_bonsai2() {
    steps::gate("bonsai2-2b");
}

#[test]
#[ignore = "needs Ternary-Bonsai-2-2B PQ2_0 and a Vulkan GPU"]
fn gpu_seam_tolerance_bonsai2_pq2_0() {
    steps::gate("bonsai2-2b-pq2_0");
}

#[test]
#[ignore = "needs Ternary-Bonsai-2-2B PTQ1_0 and a Vulkan GPU"]
fn gpu_seam_tolerance_bonsai2_ptq1_0() {
    steps::gate("bonsai2-2b-ptq1_0");
}

/// Bonsai-1.7B declares YaRN rope scaling (`qwen3`, factor 4), which infr applies on the GPU and
/// on the CPU reference alike. Its `Float` row in `tolerance/table.rs` was measured before YaRN
/// applied, so the first run of this gate on each device must be taken with
/// `measure_gpu_tolerance` to re-measure it (and with the reference cache refreshed for this
/// model).
#[test]
#[ignore = "needs Bonsai-1.7B Q1_0 and a Vulkan GPU"]
fn gpu_seam_tolerance_bonsai_q1_0() {
    steps::gate("bonsai-1.7b-q1_0");
}

#[test]
#[ignore = "needs LFM3-1.7B Q4_K_M and a Vulkan GPU"]
fn gpu_seam_tolerance_lfm3_q4() {
    steps::gate("lfm3-q4");
}

#[test]
#[ignore = "needs LFM3-1.7B F16 and a Vulkan GPU"]
fn gpu_seam_tolerance_lfm3_f16() {
    steps::gate("lfm3-f16");
}

#[test]
#[ignore = "needs ERNIE-4.5-0.3B Q4_K_M and a Vulkan GPU"]
fn gpu_seam_tolerance_ernie_q4() {
    steps::gate("ernie-0.3b-q4");
}

#[test]
#[ignore = "needs ERNIE-4.5-0.3B F16 and a Vulkan GPU"]
fn gpu_seam_tolerance_ernie_f16() {
    steps::gate("ernie-0.3b-f16");
}

/// GLM-4.7-Flash, a `deepseek2` file: latent attention and routed experts.
#[test]
#[ignore = "needs GLM-4.7-Flash Q2_K and a Vulkan GPU"]
fn gpu_seam_tolerance_glm47_flash() {
    steps::gate("glm47-flash-q2k");
}

/// The EXL3 model, a model directory (`INFR_EXL3_DUMP_MODEL`, `forced::DIR_MODELS`),
/// on its packed trellis, against the CPU reference's f32 weights. The dense
/// fallback (`exl3.native` off) holds the same row but is not a gate run: it does not fit every
/// device (the MX550's 2 GiB), and the gate has no per-model configuration.
#[test]
#[ignore = "needs the Qwen3-0.6B EXL3 3.0bpw directory and a Vulkan GPU"]
fn gpu_seam_tolerance_exl3_qwen3() {
    steps::gate("exl3-qwen3-0.6b-3.0bpw");
}

// ─── at depth (`docs/testing/gpu-tolerance.md`, "At depth") ─────────────────────────────
// Opt-in, not in the GPU gate's filter: each runs a prefill `gate::DEEP_DEPTH` tokens deep by
// default (or `INFR_TOL_DEPTH` when set) per configuration. A change to the attention kernels,
// the KV formats or paths, or the chunked prefill runs them on the devices it reaches:
// `-E 'test(gpu_deep_tolerance)'`.

#[test]
#[ignore = "deep: needs Qwen3-0.6B Q4_K_M and a Vulkan GPU"]
fn gpu_deep_tolerance_qwen3() {
    steps::gate_deep("qwen3-0.6b");
}

#[test]
#[ignore = "deep: needs gemma-3-1b-it Q4_K_M and a Vulkan GPU"]
fn gpu_deep_tolerance_gemma3() {
    steps::gate_deep("gemma3-1b");
}

#[test]
#[ignore = "deep: needs Qwen3.5-0.8B Q4_K_M and a Vulkan GPU"]
fn gpu_deep_tolerance_qwen35() {
    steps::gate_deep("qwen35-0.8b");
}
