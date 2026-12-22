//! The shadow gate's order floor on an Int8 run, against planted faults
//! (`docs/testing/gpu-tolerance.md`, "The per-row `kl_max` floor").
//!
//! The floor raises each row's `kl_max` limit to the spread of the emulated reference's own
//! summation orders, so a fault smaller than that spread at a row is not seen at that row. The
//! table-row demonstrations in the parent module do not ask for the emulated reference, so on an
//! unswitched card they never reach the shadow verdict (a switched card emulates them all the
//! same, and judges them by it). This one does on every card: a weight of the int8 path scaled
//! by a small factor stands in for a kernel scale bug (the backend runs its production kernels on
//! the wrong weight), and the shadow verdict is judged twice from the same scored runs, once with
//! the floor and once without it, which is the gate before the floor reached `Int8`. No switch is
//! needed for the second: the floor is an argument of `evaluate_prompt`.
//!
//! Each fault prints, per phase, its worst rows by margin (KL over the row's limit): the KL, the
//! bound, the floor and the pair of orders that set it, the limit `max(bound, floor)`, and what
//! the floor lifted and saved. The test asserts that the clean copy passes with the floor on,
//! that the fine fault fails with it on, and that no fault the floor-off verdict catches is lost
//! to the floor.
//!
//! A row counts as a detection of a fault only where the same row (prompt, phase, position)
//! passes in the clean copy under the same setting. A clean copy can fail the floor-off verdict
//! at a row of its own (the overrun the floor exists to absorb), and a fault that merely leaves
//! that row failing has not been detected there. The comparison is [`detections`], a pure
//! function over [`Row`]s, so its own checks run on synthetic rows.

use super::patch::Patch;
use super::{
    BLOCK_SCALE, ERNIE_Q4, LLAMA32, QWEN3, Target, open_clean, open_patched, synthetic_file,
};
use crate::forced::{self, Scored};
use infr_llama::seam::ForcedOn;
use infr_llama::tolerance::PathClass::{self, Int8};
use infr_llama::tolerance::gate::{self, Comparison, EmulatedOutcome, GateMode};
use infr_llama::tolerance::offsets::OffsetPhase;
use infr_llama::tolerance::shadow::{
    ShadowBound, ShadowClass, ShadowFailure, ShadowVerdict, evaluate_prompt,
};
use std::collections::HashSet;

/// The planted scale factors of the target's `ffn_down` (the last weight its FFN output passes
/// through), coarse to fine. The fault the Int8 phases are required to catch is the `fine` factor
/// each test passes in, which sits among them.
const FACTORS: [f32; 6] = [2.0, 1.5, 1.25, 1.10, 1.05, BLOCK_SCALE];
/// How many of a phase's rows are printed, the largest margin first.
const WORST_ROWS: usize = 3;

/// Where a scored row is: its prompt, phase and position.
type RowAt = (usize, OffsetPhase, usize);

/// One scored row of one arm (a copy of the model, judged with the floor on or off) with the
/// limits that judge it. Plain data, so the comparison between arms can be checked on synthetic
/// rows.
#[derive(Clone, Debug, PartialEq)]
struct Row {
    at: RowAt,
    class: ShadowClass,
    kl: f64,
    bound: f64,
    /// The largest KL between two emulated orders at this row (`0.0` where it has none).
    floor: f64,
    /// Whether the row's phase takes the floor at all.
    takes_floor: bool,
    /// The pair of orders that set `floor`.
    pair: Option<String>,
}

impl Row {
    /// The row's limit: the bound, raised to the floor with the floor on where the phase takes it.
    fn limit(&self, floor_on: bool) -> f64 {
        if floor_on && self.takes_floor && self.floor.is_finite() {
            self.bound.max(self.floor)
        } else {
            self.bound
        }
    }

    fn fails(&self, floor_on: bool) -> bool {
        !(self.kl.is_finite() && self.kl <= self.limit(floor_on))
    }
}

/// How many rows of a fault's arm fail, split into the ones that are detections of the fault and
/// the ones discounted because the clean copy fails the same row under the same setting.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
struct Detections {
    found: usize,
    discounted: usize,
}

impl Detections {
    fn failing(self) -> usize {
        self.found + self.discounted
    }
}

/// The detections of `fault` against `clean`, judged with the floor on or off: a failing row of
/// `fault` is one only where the same row passes in `clean`.
fn detections(fault: &[Row], clean: &[Row], floor_on: bool) -> Detections {
    let found = detected_rows(fault, clean, floor_on).len();
    let failing = fault.iter().filter(|r| r.fails(floor_on)).count();
    Detections {
        found,
        discounted: failing - found,
    }
}

/// The rows of `fault` that are detections of it: failing under the setting where the same row
/// passes in `clean`.
fn detected_rows(fault: &[Row], clean: &[Row], floor_on: bool) -> HashSet<RowAt> {
    let clean_fails: HashSet<RowAt> = clean
        .iter()
        .filter(|r| r.fails(floor_on))
        .map(|r| r.at)
        .collect();
    fault
        .iter()
        .filter(|r| r.fails(floor_on) && !clean_fails.contains(&r.at))
        .map(|r| r.at)
        .collect()
}

/// How many rows detect `fault` with the floor off and do not with it on.
fn rows_hidden_by_floor(fault: &[Row], clean: &[Row]) -> usize {
    let on = detected_rows(fault, clean, true);
    detected_rows(fault, clean, false).difference(&on).count()
}

/// Whether the floor lost a detection: the floor-off verdict detects `fault` and the verdict with
/// the floor does not.
fn floor_lost_a_detection(fault: &[Row], clean: &[Row]) -> bool {
    detections(fault, clean, false).found > 0 && detections(fault, clean, true).found == 0
}

/// One prompt's scored GPU run, its emulated offset, the floor and the report it was run under.
struct Prompt {
    report: infr_core::precision::PrecisionReport,
    scored: Scored,
    offset: Scored,
    floor: infr_llama::tolerance::order_floor::OrderFloor,
}

/// Run `test` on Vulkan against `reference` with the emulated reference on, one [`Prompt`] per
/// scored prompt of the run `name`.
fn prompts(
    t: &Target,
    reference: &forced::Reference,
    test: &forced::Case,
    run: (&str, PathClass),
) -> Vec<Prompt> {
    let reports = std::cell::RefCell::new(Vec::new());
    let cmp = Comparison {
        key: t.key,
        table: t.table,
        reference,
        test,
        on: ForcedOn::Vulkan,
        emulated: true,
        gate_mode: GateMode::Emulated,
    };
    let _guard = forced::watchdog(&format!("shadow {}", t.key), forced::GATE_TIMEOUT);
    let eval = gate::evaluate_with(
        &cmp,
        &[run],
        |pi, _, g, _| reports.borrow_mut().push((pi, g.precision.clone())),
        &mut |e| println!("{e}"),
    )
    .unwrap_or_else(|e| panic!("{e:#}"));
    let reports = reports.into_inner();
    let mut out = Vec::new();
    for (pi, outcome) in &eval.runs[0].emulated {
        let EmulatedOutcome::Scored {
            scored,
            offset,
            floor,
            ..
        } = outcome
        else {
            panic!("prompt {pi} was not emulated: {outcome:?}");
        };
        let report = reports
            .iter()
            .find(|(i, _)| i == pi)
            .and_then(|(_, r)| r.clone())
            .unwrap_or_else(|| panic!("prompt {pi} reported no precision"));
        out.push(Prompt {
            report,
            scored: (**scored).clone(),
            offset: (**offset).clone(),
            floor: (**floor).clone(),
        });
    }
    assert!(!out.is_empty(), "no prompt was emulated");
    out
}

impl Prompt {
    fn verdict(&self, floor: bool) -> ShadowVerdict {
        evaluate_prompt(
            &self.report,
            &self.scored,
            &self.offset,
            None,
            floor.then_some(&self.floor),
        )
    }

    /// The phases with a mixed Linear data type: that fails the verdict on its own (an F32 and an
    /// Int8 kernel in one decode, which RADV does on every Q4_K_M model), so it is set aside
    /// here and the metrics are what is judged.
    fn mixed(&self) -> Vec<OffsetPhase> {
        match self.verdict(true) {
            ShadowVerdict::Pass { phases, .. } | ShadowVerdict::Fail { phases, .. } => {
                phases.iter().filter(|p| p.mixed).map(|p| p.phase).collect()
            }
            ShadowVerdict::NotEmulated(why) => panic!("{why}"),
        }
    }

    /// How many of the prompt's Int8 phases there are and how many of them the floor applies to:
    /// the check that the floor was in the judgement at all, so that a verdict that ignores it
    /// (an Int8 class that takes none) cannot pass for one that has it.
    fn int8_phases(&self) -> (usize, usize) {
        match self.verdict(true) {
            ShadowVerdict::Pass { phases, .. } | ShadowVerdict::Fail { phases, .. } => {
                let int8: Vec<_> = phases
                    .iter()
                    .filter(|p| p.bound.class == ShadowClass::Int8)
                    .collect();
                (int8.len(), int8.iter().filter(|p| p.floor.active).count())
            }
            ShadowVerdict::NotEmulated(why) => panic!("{why}"),
        }
    }

    /// The verdict's failures other than a mixed phase's, with the floor on or off.
    fn metric_failures(&self, floor: bool) -> Vec<ShadowFailure> {
        self.verdict(floor)
            .structured_failures()
            .iter()
            .filter(|f| !matches!(f, ShadowFailure::MixedPhase { .. }))
            .cloned()
            .collect()
    }

    /// Every scored row of the prompt, `pi` its index, over all phases.
    fn rows(&self, pi: usize) -> Vec<Row> {
        let mut rows = Vec::new();
        for (phase, gpu, off) in [
            (OffsetPhase::First, &self.scored.first, &self.offset.first),
            (
                OffsetPhase::Prefill,
                &self.scored.prefill,
                &self.offset.prefill,
            ),
            (
                OffsetPhase::Decode,
                &self.scored.decode,
                &self.offset.decode,
            ),
        ] {
            if gpu.positions == 0 {
                continue;
            }
            let class = ShadowClass::for_phase(&self.report, phase);
            let bound = ShadowBound::from_offset(class, phase, Some(off)).kl_max;
            let takes_floor = ShadowClass::phase_takes_order_floor(&self.report, phase);
            for &(pos, kl) in &gpu.kl_rows {
                let f = self.floor.phase(phase).get(&pos);
                rows.push(Row {
                    at: (pi, phase, pos),
                    class,
                    kl,
                    bound,
                    floor: f.map_or(0.0, |f| f.kl),
                    takes_floor,
                    pair: f.map(|f| format!("{:?}/{:?}", f.pair.0, f.pair.1)),
                });
            }
        }
        rows
    }

    /// The worst `kl_max` margin of the prompt over its phases and rows (KL over the row's limit
    /// with the floor), and printed lines per phase and for its worst rows. `clean` is the clean
    /// copy's rows (empty for the clean copy itself): the floor-off failures it also fails are
    /// counted apart, as discounted.
    fn margins(&self, label: &str, pi: usize, clean: &[Row]) -> f64 {
        let rows = self.rows(pi);
        let mut worst = 0.0f64;
        for phase in OffsetPhase::ALL {
            let mut of_phase: Vec<&Row> = rows.iter().filter(|r| r.at.1 == phase).collect();
            let Some(first) = of_phase.first() else {
                continue;
            };
            let (class, bound) = (first.class, first.bound);
            let margin = |r: &Row| r.kl / r.limit(true);
            of_phase.sort_by(|a, b| margin(b).total_cmp(&margin(a)));
            let used = match self.verdict(true) {
                ShadowVerdict::Pass { phases, .. } | ShadowVerdict::Fail { phases, .. } => phases
                    .into_iter()
                    .find(|p| p.phase == phase)
                    .map_or_default(|p| p.floor),
                ShadowVerdict::NotEmulated(why) => panic!("{why}"),
            };
            let owned: Vec<Row> = of_phase.iter().map(|r| (*r).clone()).collect();
            let off = detections(&owned, clean, false);
            let on = detections(&owned, clean, true);
            println!(
                "PLANTED_SHADOW {label} prompt {pi} {phase:?} class={class} bound={bound:.4e} \
                 lifted={}/{} saved={} max_floor/bound={:.2} \
                 rows_over_bound={} of_which_clean_also_fails={} \
                 rows_over_limit={} of_which_clean_also_fails={} rows_hidden_by_floor={}",
                used.lifted,
                used.rows,
                used.saved,
                used.max_ratio,
                off.failing(),
                off.discounted,
                on.failing(),
                on.discounted,
                rows_hidden_by_floor(&owned, clean)
            );
            for r in of_phase.iter().take(WORST_ROWS) {
                println!(
                    "PLANTED_SHADOW {label} prompt {pi} {phase:?} pos={} kl={:.4e} \
                     floor={:.4e} set_by={} limit={:.4e} margin={:.3}",
                    r.at.2,
                    r.kl,
                    r.floor,
                    r.pair.as_deref().unwrap_or("-"),
                    r.limit(true),
                    margin(r)
                );
            }
            worst = infr_testkit::nan_max64(worst, worst_margin(&of_phase));
        }
        worst
    }
}

/// The largest `kl_max` margin of `rows` with the floor on, NaN if any row's is: a sort by
/// `total_cmp` puts a NaN with the sign bit set after every number.
fn worst_margin(rows: &[&Row]) -> f64 {
    rows.iter().fold(0.0, |worst, r| {
        infr_testkit::nan_max64(worst, r.kl / r.limit(true))
    })
}

/// The rows of `ps`, a copy's prompts, in phases of class `class` (`None`: any class). The Int8
/// phases are the ones the floor was extended to; a run's other phases (here an F16-operand
/// prefill, whose bound is far tighter) catch a fault with or without it.
fn arm_rows(ps: &[Prompt], class: Option<ShadowClass>) -> Vec<Row> {
    ps.iter()
        .enumerate()
        .flat_map(|(pi, p)| p.rows(pi))
        .filter(|r| class.is_none_or(|c| r.class == c))
        .collect()
}

/// Score the clean copy and each planted scale of `t`'s `ffn_down` on `run`, floor on and off; the
/// Int8 phases must catch the scale `fine` with the floor on.
///
/// The check that no detection is lost to the floor works per fault: it goes red on hardware only
/// when the floor lifts a row's limit above the fault's KL at a row that passes in the clean copy,
/// and that row was the fault's only detection. A row the clean copy already fails is not a
/// detection. [`floor_lost_a_detection`] is pure, and the tests at the bottom of the file show it
/// red on synthetic rows.
fn demonstrate_shadow(t: &Target, run: (&str, PathClass), fine: f32) {
    let Some(clean) = open_clean(t) else {
        return;
    };
    let Some(device) = forced::resident_device_beside_copy_for(t.key, clean.bytes) else {
        return;
    };
    // Served through the reference cache like the gate's own: each emulated order of each prompt
    // is computed once, and every planted copy then reads them.
    let reference_case = forced::reference_case(&clean);
    let reference = match forced::ref_cache() {
        Some(cache) => forced::Reference::cached(&reference_case, cache),
        None => forced::Reference::new(&reference_case),
    }
    .unwrap_or_else(|e| panic!("{e:#}"));
    let control = prompts(t, &reference, &clean, run);
    for (pi, p) in control.iter().enumerate() {
        println!(
            "PLANTED_SHADOW model={} device={device} fault=clean prompt {pi} mixed_phases={:?}",
            t.key,
            p.mixed()
        );
        let on = p.metric_failures(true);
        let m_on = p.margins(
            &format!("model={} device={device} fault=clean", t.key),
            pi,
            &[],
        );
        assert!(
            on.is_empty(),
            "the clean {} fails the shadow gate on {device}, prompt {pi}: {on:?}",
            t.key
        );
        assert!(m_on <= 1.0, "clean margin {m_on}");
    }
    let (int8, with_floor) = control.iter().fold((0, 0), |(a, b), p| {
        let (x, y) = p.int8_phases();
        (a + x, b + y)
    });
    println!(
        "PLANTED_SHADOW model={} device={device} int8_phases={int8} with_the_floor={with_floor}",
        t.key
    );
    assert!(
        int8 > 0 && with_floor == int8,
        "{}: {with_floor} of {int8} Int8 phases took the order floor, so the run says nothing \
         about it",
        t.key
    );
    let clean_int8 = arm_rows(&control, Some(ShadowClass::Int8));
    let clean_all = arm_rows(&control, None);
    let mut lost = Vec::new();
    let mut fine_caught = false;
    let (mut smallest_on, mut smallest_off) = (None, None);
    for factor in FACTORS {
        let synth = t.synthetic.then(|| synthetic_file(t.key));
        let src = match &synth {
            Some(f) => f.path().to_path_buf(),
            None => forced::find_model(t.key).expect("the clean model opened"),
        };
        let mut p = Patch::open(&src);
        p.scale(
            &format!("blk.{}.{}.weight", t.ffn_layer, t.ffn_last),
            None,
            factor,
        );
        let test = open_patched(t, &format!("shadow-x{factor}"), p, synth);
        let ps = prompts(t, &reference, &test, run);
        drop(test);
        let label = format!("model={} device={device} fault=ffn_down_x{factor}", t.key);
        for (pi, p) in ps.iter().enumerate() {
            p.margins(&label, pi, &clean_all);
        }
        let fault_int8 = arm_rows(&ps, Some(ShadowClass::Int8));
        let off = detections(&fault_int8, &clean_int8, false);
        let on = detections(&fault_int8, &clean_int8, true);
        let all_off = detections(&arm_rows(&ps, None), &clean_all, false);
        let all_on = detections(&arm_rows(&ps, None), &clean_all, true);
        println!(
            "PLANTED_SHADOW {label} caught_int8_floor_on={} caught_int8_floor_off={} \
             int8_floor_on_failures={} discounted_as_clean_failures={} \
             int8_floor_off_failures={} discounted_as_clean_failures={} \
             caught_any_floor_on={} caught_any_floor_off={}",
            on.found > 0,
            off.found > 0,
            on.failing(),
            on.discounted,
            off.failing(),
            off.discounted,
            all_on.found > 0,
            all_off.found > 0,
        );
        if floor_lost_a_detection(&fault_int8, &clean_int8) {
            lost.push(factor);
        }
        if on.found > 0 {
            smallest_on = Some(factor);
        }
        if off.found > 0 {
            smallest_off = Some(factor);
        }
        if factor == fine {
            fine_caught = on.found > 0;
        }
    }
    println!(
        "PLANTED_SHADOW model={} device={device} smallest_int8_fault_caught: floor_on=ffn_down_x{smallest_on:?} \
         floor_off=ffn_down_x{smallest_off:?}",
        t.key
    );
    assert!(
        lost.is_empty(),
        "the floor lost faults the floor-off gate caught: ffn_down scaled by {lost:?}"
    );
    assert!(
        fine_caught,
        "the fine fault (ffn_down x{fine}) passes the shadow gate's Int8 phases with the floor on"
    );
}

/// Qwen3-0.6B Q4_K_M, the shipped int8 kernels, shadow verdict with the Int8 order floor.
#[test]
#[ignore = "needs Qwen3-0.6B Q4_K_M and a Vulkan GPU"]
fn gpu_planted_shadow_int8_qwen3() {
    if forced::step::left_to_the_run_step() {
        return;
    }
    demonstrate_shadow(&QWEN3, ("gpu", Int8), 1.10);
}

/// Llama-3.2-1B-Instruct Q4_K_M, the same.
#[test]
#[ignore = "needs Llama-3.2-1B-Instruct Q4_K_M and a Vulkan GPU"]
fn gpu_planted_shadow_int8_llama32() {
    if forced::step::left_to_the_run_step() {
        return;
    }
    demonstrate_shadow(&LLAMA32, ("gpu", Int8), 1.10);
}

/// ERNIE-4.5-0.3B Q4_K_M, the model whose Int8 decode overran its limit on the RX 7900 XTX
/// (docs/backlog/shadow-gate-findings.md) and the cell where the floor lifts a row far above the
/// bound there.
#[test]
#[ignore = "needs ERNIE-4.5-0.3B Q4_K_M and a Vulkan GPU"]
fn gpu_planted_shadow_int8_ernie_q4() {
    if forced::step::left_to_the_run_step() {
        return;
    }
    demonstrate_shadow(&ERNIE_Q4, ("gpu", Int8), 1.10);
}

mod tests {
    use super::*;

    /// A decode row of prompt 0 at `pos` in an Int8 phase whose bound is `bound`.
    fn row(pos: usize, kl: f64, bound: f64, floor: f64) -> Row {
        Row {
            at: (0, OffsetPhase::Decode, pos),
            class: ShadowClass::Int8,
            kl,
            bound,
            floor,
            takes_floor: true,
            pair: None,
        }
    }

    /// 0.0 / 0.0 has its sign bit set on x86, which `total_cmp` orders below every number.
    #[test]
    fn a_nan_row_of_either_sign_makes_the_worst_margin_nan() {
        for nan in [f64::NAN, -f64::NAN] {
            let rows = [row(3, 0.1, 1.0, 0.2), row(5, nan, 1.0, 0.2)];
            let worst = worst_margin(&[&rows[0], &rows[1]]);
            assert!(worst.is_nan(), "{nan} read as {worst}");
        }
    }

    #[test]
    fn a_floor_that_lifts_a_failing_row_above_its_fault_is_a_lost_detection() {
        // The clean copy passes everywhere. The fault fails the floor-off verdict at row 5, where
        // the floor lifts the limit above the fault's KL, and nowhere else: only the floor-off
        // arm detects it.
        let clean = [row(3, 0.1, 1.0, 0.2), row(5, 0.1, 1.0, 3.0)];
        let fault = [row(3, 0.1, 1.0, 0.2), row(5, 2.0, 1.0, 3.0)];
        assert_eq!(
            detections(&fault, &clean, false),
            Detections {
                found: 1,
                discounted: 0
            }
        );
        assert_eq!(detections(&fault, &clean, true), Detections::default());
        assert!(floor_lost_a_detection(&fault, &clean));
    }

    #[test]
    fn the_rows_hidden_by_the_floor_are_the_set_difference_not_the_count_difference() {
        // Row 5 detects the fault floor-off only. Row 7 is one the clean copy fails floor-off
        // (discounted there) and passes floor-on, where the fault still fails it: detected only
        // with the floor on. The counts are equal, so a count difference says 0 hidden.
        let clean = [row(5, 0.1, 1.0, 3.0), row(7, 2.0, 1.0, 3.0)];
        let fault = [row(5, 2.0, 1.0, 3.0), row(7, 5.0, 1.0, 3.0)];
        assert_eq!(detections(&fault, &clean, false).found, 1);
        assert_eq!(detections(&fault, &clean, true).found, 1);
        assert_eq!(rows_hidden_by_floor(&fault, &clean), 1);
    }

    #[test]
    fn a_fault_failing_only_where_the_clean_copy_fails_is_not_a_detection() {
        // The clean copy fails the floor-off verdict at row 5 (the overrun the floor absorbs) and
        // the fault fails there too, by less: nothing was detected, so nothing was lost.
        let clean = [row(3, 0.1, 1.0, 0.2), row(5, 2.0, 1.0, 3.0)];
        let fault = [row(3, 0.1, 1.0, 0.2), row(5, 1.5, 1.0, 3.0)];
        assert_eq!(
            detections(&fault, &clean, false),
            Detections {
                found: 0,
                discounted: 1
            }
        );
        assert!(!floor_lost_a_detection(&fault, &clean));
    }

    #[test]
    fn the_overrun_row_of_a_clean_copy_is_not_a_loss_and_a_real_detection_is_kept() {
        // The shape measured on the RX 7900 XTX, ERNIE-Q4 prompt 0 decode: the clean copy sits
        // over the bound at position 36 and under the floor there, and the faults keep that row
        // over the bound whatever their size. A fault that fails nowhere else is not detected by
        // either arm; one that also fails another row is detected by both.
        let bound = 1.686e-2;
        let clean = [
            row(20, 1.0e-3, bound, 1.0e-3),
            row(36, 2.6301e-2, bound, 4.8013e-2),
        ];
        let small = [
            row(20, 1.1e-3, bound, 1.0e-3),
            row(36, 1.9956e-2, bound, 4.8013e-2),
        ];
        assert_eq!(
            detections(&small, &clean, false),
            Detections {
                found: 0,
                discounted: 1
            }
        );
        assert!(!floor_lost_a_detection(&small, &clean));
        let large = [
            row(20, 2.5e-2, bound, 1.0e-3),
            row(36, 2.8090e-2, bound, 4.8013e-2),
        ];
        assert_eq!(
            detections(&large, &clean, false),
            Detections {
                found: 1,
                discounted: 1
            }
        );
        assert_eq!(
            detections(&large, &clean, true),
            Detections {
                found: 1,
                discounted: 0
            }
        );
        assert!(!floor_lost_a_detection(&large, &clean));
    }
}
