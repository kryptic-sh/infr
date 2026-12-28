//! What the gate holds a switched card to (`tolerance::switch_over`): the emulated checks in place
//! of the tolerance rows, on the synthetic f32 llama driven on the CPU.

use super::*;

/// A uniform emulation whose Linears read their activations as `act` says, nothing else rounded.
pub fn uniform_emulation(act: infr_cpu::emulation::ActEmu) -> infr_cpu::emulation::Emulation {
    use infr_core::precision::{MinSum, Round};
    use infr_cpu::emulation::{Emulation, LinearEmu};
    Emulation::uniform(
        LinearEmu {
            act,
            weight: Round::None,
            min: MinSum::None,
        },
        Round::None,
    )
}

/// An f32 report of one prefill and one decode Linear.
fn f32_report() -> infr_core::precision::PrecisionReport {
    prefill_report(&[(0, infr_core::precision::Act::F32, "native_gemm_fma")])
}

/// The synthetic f32 llama as a deep case: its long prompt alone, scored on its tail, its
/// emulated runs not asked for. `scaled` plants the red-path bug.
fn synthetic_deep(scaled: bool) -> forced::Case {
    let bug = scaled.then_some((RED_TENSOR, RED_SCALE));
    let mut case = forced::open_case_scaled("synthetic-f32", bug).expect("synthetic model");
    case.prompts = vec![case.prompts[2].clone()];
    case.tail = Some(32);
    assert!(!case.deep_emulate);
    case
}

/// A planted known defect of the EXL3 rows' `gpu` run, excusing the refusal a test plants. Its
/// own, so that the test does not depend on what the live table holds.
const PLANTED_REFUSAL: infr_llama::tolerance::known_defects::KnownDefect = {
    use infr_llama::tolerance::known_defects::{DefectMatch, DeviceScope, KnownDefect};
    KnownDefect {
        id: "planted-refusal",
        backlog: "B-PLANTED",
        model: "exl3-qwen3-0.6b-3.0bpw",
        config: "gpu",
        scope: DeviceScope::Any,
        matcher: DefectMatch::NotEmulated {
            reason_contains: "the CPU built another graph than the GPU ran",
        },
        note: "planted",
    }
};

/// Raise the reference's own top token by one nat on every row of `rows` of a run: a KL past the
/// f32 floors that changes no top-1.
pub fn boost_top_token(g: &mut infr_llama::seam::ForcedLogits, rows: std::ops::Range<usize>) {
    for row in g
        .logits
        .chunks_exact_mut(g.vocab)
        .skip(rows.start)
        .take(rows.len())
    {
        let top = (0..row.len())
            .max_by(|&a, &b| row[a].total_cmp(&row[b]))
            .expect("a vocabulary");
        row[top] += 1.0;
    }
}

/// [`boost_top_token`] on the decode rows alone.
fn boost_decode(g: &mut infr_llama::seam::ForcedLogits) {
    let rows = g.prefill_rows..g.positions.len();
    boost_top_token(g, rows);
}

/// Planted known defects excusing what [`boost_decode`] does to the `gpu` run held to
/// Qwen3.5-0.8B's rows, whatever it measures.
const PLANTED_DECODE_MISS: [infr_llama::tolerance::known_defects::KnownDefect; 2] = {
    use infr_llama::tolerance::known_defects::{DefectMatch, DeviceScope, KnownDefect};
    const fn entry(id: &'static str, metric: &'static str) -> KnownDefect {
        KnownDefect {
            id,
            backlog: "B-PLANTED",
            model: "Qwen3.5-0.8B-Q4_K_M.gguf",
            config: "gpu",
            scope: DeviceScope::Any,
            matcher: DefectMatch::Numeric {
                phase: "decode",
                metric,
                max_measured: 1.0e3,
            },
            note: "planted",
        }
    }
    [
        entry("planted-decode-kl-max", "kl_max"),
        entry("planted-decode-kl-mean", "kl_mean"),
    ]
};

/// One evaluation of `test`'s `gpu` run on the CPU against `reference`, held to `table`, under
/// `(emulated, gate_mode)`, as `card`: `adjust` edits each forced run after the card's facts are
/// set. The verdict, with no greedy half, and the log.
pub fn evaluate_as(
    card: Card,
    table: &str,
    reference: &forced::Reference,
    test: &forced::Case,
    mode: (bool, infr_llama::tolerance::gate::GateMode),
    adjust: impl FnMut(usize, &mut infr_llama::seam::ForcedLogits),
    emulation: impl FnMut(
        &infr_core::precision::PrecisionReport,
    ) -> Result<infr_cpu::emulation::Emulation, infr_cpu::emulation::Refusal>,
) -> (infr_llama::tolerance::gate::Verdict, String) {
    evaluate_against(
        infr_llama::tolerance::known_defects::KNOWN_DEFECTS,
        card,
        table,
        reference,
        test,
        mode,
        adjust,
        emulation,
    )
}

/// [`evaluate_as`] with `defects` in place of the known-defect table.
#[expect(
    clippy::too_many_arguments,
    reason = "each is one input of an evaluation, and the tests vary them one at a time"
)]
fn evaluate_against(
    defects: &[infr_llama::tolerance::known_defects::KnownDefect],
    card: Card,
    table: &str,
    reference: &forced::Reference,
    test: &forced::Case,
    (emulated, gate_mode): (bool, infr_llama::tolerance::gate::GateMode),
    mut adjust: impl FnMut(usize, &mut infr_llama::seam::ForcedLogits),
    emulation: impl FnMut(
        &infr_core::precision::PrecisionReport,
    ) -> Result<infr_cpu::emulation::Emulation, infr_cpu::emulation::Refusal>,
) -> (infr_llama::tolerance::gate::Verdict, String) {
    use infr_llama::tolerance::gate::{self, Comparison, Verdict};
    let cmp = Comparison {
        key: table,
        table,
        reference,
        test,
        on: infr_llama::seam::ForcedOn::CpuReference,
        emulated,
        gate_mode,
        switched: infr_llama::tolerance::switch_over::CANDIDATE_DEVICES,
    };
    let mut log = String::new();
    let forced = gate::evaluate_against(
        defects,
        &cmp,
        &[("gpu", Float)],
        |_, _, _, _| {},
        |pi, _, g| {
            on_card(g, card);
            adjust(pi, g);
        },
        emulation,
        &mut |e| log.push_str(&e.to_string()),
    )
    .expect("the evaluation ran");
    let verdict = Verdict {
        forced,
        greedy: Default::default(),
    };
    (verdict, log)
}

/// `clean`'s run stands in for a GPU that computes its activations in bf16: its logits are those
/// of its own emulated reference, so the shadow gate finds nothing, and they are far past
/// `table`'s row against f32. The reports stay f32 ones, so the shadow gate's near-tie margins
/// are the f32 ones.
fn assert_the_row_binds_only_unswitched_cards(clean: forced::Case, table: &str) {
    use infr_core::precision::Round;
    use infr_cpu::emulation::ActEmu;
    use infr_llama::tolerance::gate::GateMode;
    use infr_llama::tolerance::oracle::{Emulated, Query};

    let reference = forced::reference(&clean);
    let bf16 = || uniform_emulation(ActEmu::Round(Round::Bf16));
    let gpu: Vec<Vec<f32>> = reference
        .runs
        .iter()
        .zip(&clean.prompts)
        .map(|(r, ids)| {
            let emulated = Emulated {
                emulation: std::sync::Arc::new(bf16()),
                shape: r.shape,
            };
            let q = Query::along(r, clean.head(ids), r.routing.as_ref(), None);
            reference
                .oracle()
                .run_emulated(&q, &emulated)
                .expect("bf16 emulated run")
                .logits
        })
        .collect();
    let run = |card| {
        evaluate_as(
            card,
            table,
            &reference,
            &clean,
            (true, GateMode::TableWithShadow),
            |pi, g| {
                g.logits.clone_from(&gpu[pi]);
                g.precision = Some(f32_report());
            },
            |_| Ok(bf16()),
        )
    };

    let (unswitched, log) = run(RDNA3_CARD);
    assert!(
        !unswitched.forced.bound_failures.is_empty(),
        "the stand-in is within its row, so this shows nothing"
    );
    assert!(settle_fails(&unswitched));
    let o = &unswitched.forced.runs[0];
    assert!(o.row_binds);
    assert!(o.checks().iter().all(|(_, c)| c.binding));
    assert!(!log.contains("not bind"), "{log}");

    for card in [XE1_CARD, MX550_CARD] {
        let (verdict, log) = run(card);
        assert!(
            verdict.forced.failures.is_empty(),
            "{card:?}: {:?}",
            verdict.forced.failures
        );
        assert!(!settle_fails(&verdict));
        let o = &verdict.forced.runs[0];
        assert!(!o.row_binds);
        assert_eq!(
            o.shadow.as_ref().expect("shadow outcome").emulated_prompts,
            clean.prompts.len()
        );
        let checks = o.checks();
        assert!(checks.iter().any(|(_, c)| !c.pass), "{checks:?}");
        assert!(checks.iter().all(|(_, c)| !c.binding), "{checks:?}");
        assert!(
            log.contains("the tolerance row's limits do not bind on this card"),
            "{log}"
        );
        assert!(
            log.contains("not binding on this card (tolerance row): "),
            "{log}"
        );
    }
}

#[test]
fn a_run_past_its_row_but_within_the_emulated_bound_fails_only_an_unswitched_card() {
    let clean = forced::open_case("synthetic-f32").expect("synthetic model");
    assert_the_row_binds_only_unswitched_cards(clean, "synthetic-f32");
}

#[test]
fn a_deep_run_past_its_row_but_within_the_emulated_bound_fails_only_an_unswitched_card() {
    assert_the_row_binds_only_unswitched_cards(synthetic_deep(false), "Qwen3-0.6B-Q4_K_M.gguf");
}

/// With no card switched the shadow gate only logs: a run its row passes keeps that verdict
/// however far it is from its emulated reference, on the candidate cards too. It takes the
/// shipped list, so it goes red when a card is listed: that change alters the card's verdicts.
#[test]
fn with_no_card_switched_a_shadow_failure_changes_no_row_verdict() {
    use infr_core::precision::Round;
    use infr_cpu::emulation::ActEmu;
    use infr_llama::tolerance::gate::{self, Comparison, GateMode, Verdict};

    const TABLE: &str = "synthetic-f32";
    let clean = forced::open_case(TABLE).expect("synthetic model");
    let reference = forced::reference(&clean);
    let runs = gate::runs_for(TABLE).expect("the synthetic model's row");
    // The run is the f32 one, so its row passes; the emulation given for it is a bf16 one.
    let run = |card, emulated| {
        let cmp = Comparison {
            key: TABLE,
            table: TABLE,
            reference: &reference,
            test: &clean,
            on: infr_llama::seam::ForcedOn::CpuReference,
            emulated,
            gate_mode: GateMode::TableWithShadow,
            switched: infr_llama::tolerance::switch_over::SWITCHED_DEVICES,
        };
        let forced = gate::evaluate_with_emulation(
            &cmp,
            &runs,
            |_, _, _, _| {},
            |_, _, g| {
                on_card(g, card);
                g.precision = Some(f32_report());
            },
            |_| Ok(uniform_emulation(ActEmu::Round(Round::Bf16))),
            &mut |_| {},
        )
        .expect("the evaluation ran");
        Verdict {
            forced,
            greedy: Default::default(),
        }
    };
    for card in [XE1_CARD, MX550_CARD, RDNA3_CARD] {
        let rows_alone = run(card, false);
        let shadowed = run(card, true);
        let shadow = shadowed.forced.runs[0].shadow.as_ref().expect("shadow");
        assert!(
            !shadow.failures.is_empty(),
            "{card:?}: the shadow gate passed, so this shows nothing"
        );
        assert_eq!(
            shadowed.forced.failures, rows_alone.forced.failures,
            "{card:?}"
        );
        assert_eq!(
            shadowed.forced.bound_failures, rows_alone.forced.bound_failures,
            "{card:?}"
        );
        assert!(shadowed.forced.failures.is_empty(), "{card:?}");
        assert!(shadowed.forced.runs.iter().all(|o| o.row_binds), "{card:?}");
        assert!(!settle_fails(&shadowed), "{card:?}");
    }
}

/// On a switched card no row binds, so a run the shadow gate would hold only a part of is an
/// error: a case that leaves a prompt out of its emulation, and a run that took canvas denoise
/// steps, which the gate scores none of. A card that is not switched takes both, its rows holding
/// what the shadow gate does not.
#[test]
fn a_switched_card_refuses_a_run_the_shadow_gate_would_hold_only_a_part_of() {
    use infr_core::precision::{Act, Phase, PrecisionReport};
    use infr_cpu::emulation::ActEmu;
    use infr_llama::tolerance::gate::{self, Comparison, EmulatedPrompts, GateMode};

    const TABLE: &str = "synthetic-f32";
    let whole = forced::open_case(TABLE).expect("synthetic model");
    let mut partly = forced::open_case(TABLE).expect("synthetic model");
    partly.emulated_prompts = EmulatedPrompts::Only {
        indices: &[1, 2],
        why: "the reason given",
    };
    // A list that leaves nothing out is no restriction.
    let mut listed = forced::open_case(TABLE).expect("synthetic model");
    listed.emulated_prompts = EmulatedPrompts::Only {
        indices: &[0, 1, 2],
        why: "the reason given",
    };
    let denoise = PrecisionReport::from_tags(
        &[linear_tag(Phase::Denoise, 0, Act::F32, "native_gemm_fma")],
        &[],
        &[],
    );
    // The evaluation reads the list off the reference's case.
    let run = |test: &forced::Case, report: &PrecisionReport, card| {
        let reference = forced::reference(test);
        let cmp = Comparison {
            key: TABLE,
            table: TABLE,
            reference: &reference,
            test,
            on: infr_llama::seam::ForcedOn::CpuReference,
            emulated: true,
            gate_mode: GateMode::TableWithShadow,
            switched: infr_llama::tolerance::switch_over::CANDIDATE_DEVICES,
        };
        gate::evaluate_with_emulation(
            &cmp,
            &[("gpu", Float)],
            |_, _, _, _| {},
            |_, _, g| {
                on_card(g, card);
                g.precision = Some(report.clone());
            },
            |_| Ok(uniform_emulation(ActEmu::None)),
            &mut |_| {},
        )
        .map(|_| ())
        .map_err(|e| format!("{e:#}"))
    };
    let f32_run = f32_report();
    for (test, report, said) in [
        (&partly, &f32_run, "the case emulates only prompts [1, 2]"),
        (&whole, &denoise, "the run took canvas denoise steps"),
    ] {
        let refused = run(test, report, XE1_CARD).expect_err(said);
        assert!(refused.contains(said), "{said}: {refused}");
        assert_eq!(run(test, report, RDNA3_CARD), Ok(()), "{said}");
    }
    assert_eq!(run(&listed, &f32_run, XE1_CARD), Ok(()));
}

#[test]
fn a_run_with_no_precision_report_fails_a_switched_card() {
    use infr_llama::tolerance::gate::GateMode;
    let clean = forced::open_case("synthetic-f32").expect("synthetic model");
    let reference = forced::reference(&clean);
    for mode in [GateMode::TableWithShadow, GateMode::Emulated] {
        let run = |card| {
            evaluate_as(
                card,
                "synthetic-f32",
                &reference,
                &clean,
                (false, mode),
                |_, g| g.precision = None,
                |_| panic!("no report to build a table from"),
            )
            .0
        };
        let unswitched = run(RDNA3_CARD);
        assert!(
            unswitched.forced.failures.is_empty(),
            "{mode:?}: {:?}",
            unswitched.forced.failures
        );
        // The emulated gate decides in its own mode, so there no row binds on any card.
        let o = &unswitched.forced.runs[0];
        assert_eq!(o.row_binds, mode == GateMode::TableWithShadow);
        assert!(o.checks().iter().all(|(_, c)| c.binding == o.row_binds));
        let switched = run(XE1_CARD);
        let refused = switched
            .forced
            .failures
            .iter()
            .filter(|f| f.contains("reported no precision"))
            .count();
        assert_eq!(
            refused,
            clean.prompts.len(),
            "{mode:?}: {:?}",
            switched.forced.failures
        );
        assert!(switched.forced.bound_failures.is_empty());
        assert!(settle_fails(&switched));
    }
}

/// The one refusal a planted known defect of the EXL3 rows accounts for, and the same refusal
/// under a model that has no such entry. The entry excuses a prompt, never a run nothing scored.
#[test]
fn a_switched_card_passes_a_refusal_only_when_known_and_another_prompt_is_scored() {
    use infr_core::precision::Phase;
    use infr_cpu::emulation::{ActEmu, Refusal};
    use infr_llama::tolerance::gate::GateMode;
    let clean = forced::open_case("synthetic-f32").expect("synthetic model");
    let reference = forced::reference(&clean);
    let prompts = clean.prompts.len();
    for mode in [GateMode::TableWithShadow, GateMode::Emulated] {
        // The first `refuse` prompts' emulated runs are refused, the rest made.
        let run = |card, table, refuse: usize| {
            let mut asked = 0;
            evaluate_against(
                &[PLANTED_REFUSAL],
                card,
                table,
                &reference,
                &clean,
                (true, mode),
                |_, g| g.precision = Some(f32_report()),
                |_| {
                    asked += 1;
                    if asked > refuse {
                        return Ok(uniform_emulation(ActEmu::None));
                    }
                    Err(Refusal::Unsupported {
                        phase: Phase::Prefill,
                        graph: 1,
                        index: 0,
                        why: "the CPU built another graph than the GPU ran".into(),
                    })
                },
            )
        };
        let unscored = |failures: &[String]| {
            failures
                .iter()
                .filter(|f| f.contains("nothing scored the run"))
                .count()
        };
        let excused = |not_exercised: &[String]| {
            not_exercised
                .iter()
                .filter(|n| n.contains("accounted for by a known defect"))
                .count()
        };
        let (_, log) = run(RDNA3_CARD, "synthetic-f32", prompts);
        assert!(
            log.contains("the f32 reference's rows above stand alone"),
            "{log}"
        );
        let (unnamed, log) = run(XE1_CARD, "synthetic-f32", prompts);
        assert!(
            log.contains("rows above do not bind on this card") && !log.contains("stand alone"),
            "{log}"
        );
        let failures = &unnamed.forced.failures;
        let refused = failures
            .iter()
            .filter(|f| f.contains("not emulated"))
            .count();
        assert_eq!(refused, prompts, "{mode:?}: {failures:?}");
        assert_eq!(unscored(failures), 0, "{mode:?}: {failures:?}");
        assert!(settle_fails(&unnamed));

        let (named, _) = run(XE1_CARD, "exl3-qwen3-0.6b-3.0bpw", prompts);
        let failures = &named.forced.failures;
        assert_eq!(failures.len(), 1, "{mode:?}: {failures:?}");
        assert_eq!(unscored(failures), 1, "{mode:?}: {failures:?}");
        assert!(named.forced.bound_failures.is_empty());
        assert_eq!(excused(&named.forced.not_exercised), prompts, "{mode:?}");
        assert!(settle_fails(&named));

        let (partly, _) = run(XE1_CARD, "exl3-qwen3-0.6b-3.0bpw", prompts - 1);
        assert!(
            partly.forced.failures.is_empty(),
            "{mode:?}: {:?}",
            partly.forced.failures
        );
        assert_eq!(
            excused(&partly.forced.not_exercised),
            prompts - 1,
            "{mode:?}"
        );
        assert!(!settle_fails(&partly));
    }
}

/// A comparison that asks for no emulated run is emulated on a switched card all the same, and so
/// is a deep case that asks for none: the planted bug fails them on the shadow gate's bound.
#[test]
fn a_switched_card_is_emulated_when_nobody_asks_and_held_to_the_emulated_bound() {
    use infr_cpu::emulation::ActEmu;
    use infr_llama::tolerance::gate::GateMode;
    let cases = [
        (
            forced::open_case("synthetic-f32").expect("synthetic model"),
            forced::open_case_scaled("synthetic-f32", Some((RED_TENSOR, RED_SCALE)))
                .expect("synthetic model"),
            "synthetic-f32",
            false,
        ),
        (
            synthetic_deep(false),
            synthetic_deep(true),
            "Qwen3-0.6B-Q4_K_M.gguf",
            true,
        ),
    ];
    for (clean, scaled, table, emulated) in cases {
        let reference = forced::reference(&clean);
        let run = |card| {
            evaluate_as(
                card,
                table,
                &reference,
                &scaled,
                (emulated, GateMode::TableWithShadow),
                |_, g| g.precision = Some(f32_report()),
                |_| Ok(uniform_emulation(ActEmu::None)),
            )
            .0
        };
        let unswitched = run(RDNA3_CARD);
        assert!(
            !unswitched.forced.bound_failures.is_empty()
                && !unswitched
                    .forced
                    .bound_failures
                    .iter()
                    .any(|f| f.contains("shadow")),
            "{table}: {:?}",
            unswitched.forced.bound_failures
        );
        let switched = run(XE1_CARD);
        let bounds = &switched.forced.bound_failures;
        assert!(
            bounds.iter().any(|f| f.contains("shadow: "))
                && bounds.iter().all(|f| f.contains("shadow: ")),
            "{table}: {bounds:?}"
        );
        assert!(settle_fails(&switched));
    }
}

/// A planted bug is caught by a comparison: a run the emulation refused catches nothing, and
/// passes only for a bug that changes the graph, on a switched card.
#[test]
fn a_refusal_passes_only_a_planted_bug_that_changes_the_graph() {
    use infr_core::precision::Phase;
    use infr_cpu::emulation::{ActEmu, Refusal};
    use infr_llama::tolerance::gate::GateMode;
    let clean = forced::open_case("synthetic-f32").expect("synthetic model");
    let scaled = forced::open_case_scaled("synthetic-f32", Some((RED_TENSOR, RED_SCALE)))
        .expect("synthetic model");
    let reference = forced::reference(&clean);
    let run = |card, refuse: bool| {
        let eval = evaluate_as(
            card,
            "synthetic-f32",
            &reference,
            &scaled,
            (false, GateMode::TableWithShadow),
            |_, g| g.precision = Some(f32_report()),
            |_| {
                if refuse {
                    Err(Refusal::Unsupported {
                        phase: Phase::Prefill,
                        graph: 1,
                        index: 0,
                        why: "no such graph".into(),
                    })
                } else {
                    Ok(uniform_emulation(ActEmu::None))
                }
            },
        )
        .0
        .forced;
        (eval.runs[0].row_binds, eval.failures)
    };
    let (row_binds, refused) = run(XE1_CARD, true);
    assert!(!row_binds, "the Xe1 card is switched");
    let catch = catch::catches(&refused, "gpu");
    assert!(catch.caught.is_empty(), "{:?}", catch.caught);
    assert_eq!(catch.refused.len(), clean.prompts.len(), "{refused:?}");
    use catch::Judged;
    assert_eq!(catch.judge(true, row_binds, false), Judged::ExpectedRefusal);
    assert_eq!(catch.judge(false, row_binds, false), Judged::Refused);
    assert_eq!(catch.judge(false, row_binds, true), Judged::Refused);
    assert_eq!(catch.judge(true, true, false), Judged::Refused);
    let nothing = catch::catches(&[], "gpu");
    assert_eq!(nothing.judge(true, row_binds, false), Judged::Missed);
    for card in [XE1_CARD, RDNA3_CARD] {
        let (row_binds, crossed) = run(card, false);
        let catch = catch::catches(&crossed, "gpu");
        assert!(!catch.caught.is_empty(), "{card:?}: {crossed:?}");
        assert!(catch.refused.is_empty(), "{card:?}: {:?}", catch.refused);
        assert_eq!(catch.judge(true, row_binds, false), Judged::Caught);
    }
    // A mix is no failure: it catches nothing.
    let mixed = evaluate_as(
        XE1_CARD,
        "synthetic-f32",
        &reference,
        &clean,
        (false, GateMode::TableWithShadow),
        |_, g| g.precision = Some(mixed_decode_report()),
        |_| Ok(uniform_emulation(ActEmu::None)),
    )
    .0
    .forced
    .failures;
    assert!(mixed.is_empty(), "{mixed:?}");
    let catch = catch::catches(&mixed, "gpu");
    assert_eq!(catch.judge(false, false, false), Judged::Missed);
    for (judged, passes, word) in [
        (Judged::Caught, true, "caught"),
        (Judged::ExpectedRefusal, true, "refused"),
        (Judged::AllowedMiss, true, "missed"),
        (Judged::Refused, false, "refused"),
        (Judged::Missed, false, "missed"),
    ] {
        assert_eq!(
            (judged.passes(), judged.verdict()),
            (passes, word),
            "{judged:?}"
        );
    }
}

/// The synthetic run is held to the rows of a real model and to planted known defects of it,
/// which name the over-bound decode of the run: a switched card passes it.
#[test]
fn a_failure_a_known_defect_explains_leaves_a_switched_device_green() {
    use infr_cpu::emulation::ActEmu;
    use infr_llama::tolerance::gate::GateMode;
    let clean = forced::open_case("synthetic-f32").expect("synthetic model");
    let reference = forced::reference(&clean);
    let (verdict, _) = evaluate_against(
        &PLANTED_DECODE_MISS,
        XE1_CARD,
        "Qwen3.5-0.8B-Q4_K_M.gguf",
        &reference,
        &clean,
        (true, GateMode::TableWithShadow),
        |_, g| {
            g.precision = Some(f32_report());
            boost_decode(g);
        },
        |_| Ok(uniform_emulation(ActEmu::None)),
    );
    let shadow = verdict.forced.runs[0]
        .shadow
        .as_ref()
        .expect("shadow outcome");
    assert!(
        !shadow.known_defects.matched_known.is_empty(),
        "nothing matched a known defect: {:?}",
        shadow.failures
    );
    assert!(
        verdict.forced.failures.is_empty(),
        "{:?}",
        verdict.forced.failures
    );
    assert!(!settle_fails(&verdict));
}

/// The known defects were calibrated on the short prompts, so the failure one of them names on
/// the Xe1 ([`a_failure_a_known_defect_explains_leaves_a_switched_device_green`]) still fails a
/// deep run.
#[test]
fn a_known_defect_of_the_short_prompts_excuses_nothing_at_depth() {
    use infr_cpu::emulation::ActEmu;
    use infr_llama::tolerance::gate::GateMode;
    let deep = synthetic_deep(false);
    let reference = forced::reference(&deep);
    let (verdict, _) = evaluate_against(
        &PLANTED_DECODE_MISS,
        XE1_CARD,
        "Qwen3.5-0.8B-Q4_K_M.gguf",
        &reference,
        &deep,
        (true, GateMode::TableWithShadow),
        |_, g| {
            g.precision = Some(f32_report());
            boost_decode(g);
        },
        |_| Ok(uniform_emulation(ActEmu::None)),
    );
    let bounds = &verdict.forced.bound_failures;
    assert!(
        bounds
            .iter()
            .any(|f| f.contains("shadow: decode [F32]: kl_")),
        "{bounds:?}"
    );
    let shadow = verdict.forced.runs[0].shadow.as_ref().expect("shadow");
    assert!(shadow.known_defects.matched_known.is_empty());
    assert!(settle_fails(&verdict));
}

/// The greedy check's token rule is no part of the rows' switch: a miss fails a switched card.
#[test]
fn a_greedy_token_miss_fails_a_switched_card() {
    use infr_cpu::emulation::ActEmu;
    use infr_llama::tolerance::gate::GateMode;
    let clean = forced::open_case("synthetic-f32").expect("synthetic model");
    let reference = forced::reference(&clean);
    let (mut verdict, _) = evaluate_as(
        XE1_CARD,
        "synthetic-f32",
        &reference,
        &clean,
        (true, GateMode::TableWithShadow),
        |_, g| g.precision = Some(f32_report()),
        |_| Ok(uniform_emulation(ActEmu::None)),
    );
    assert!(!verdict.forced.runs[0].row_binds);
    assert!(!settle_fails(&verdict));
    let miss = "gpu greedy: the greedy token differs".to_string();
    verdict.greedy.failures.push(miss.clone());
    verdict.greedy.bound_failures.push(miss.clone());
    assert_eq!(verdict.bound_failures(), [miss.as_str()]);
    let why = settle_panic(&verdict).expect("a greedy miss passed settle");
    assert!(why.contains(&miss), "{why}");
}
