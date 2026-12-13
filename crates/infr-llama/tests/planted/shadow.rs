//! The shadow gate's order floor on an Int8 run, against planted faults (plan 23 S9;
//! `docs/testing/gpu-tolerance.md`, "The per-row `kl_max` floor").
//!
//! The floor raises each row's `kl_max` limit to the spread of the emulated reference's own
//! summation orders, so a fault smaller than that spread at a row is not seen at that row. The
//! table-row demonstrations in the parent module never reach the shadow verdict (they run with
//! the emulated reference off), so this one does: a weight of the int8 path scaled by a small
//! factor stands in for a kernel scale bug (the backend runs its production kernels on the wrong
//! weight), and the shadow verdict is judged twice from the same scored runs, once with the floor
//! and once without it, which is the gate before the floor reached `Int8`. No switch is needed
//! for the second: the floor is an argument of `evaluate_prompt`.
//!
//! Each fault prints, per phase, its worst rows by margin (KL over the row's limit): the KL, the
//! bound, the floor and the pair of orders that set it, the limit `max(bound, floor)`, and what
//! the floor lifted and saved. The test asserts that the clean copy passes with the floor on,
//! that the fine fault fails with it on, and that no fault the floor-off verdict catches is lost
//! to the floor.

use super::patch::Patch;
use super::{
    open_clean, open_patched, synthetic_file, Target, BLOCK_SCALE, ERNIE_Q4, LLAMA32, QWEN3,
};
use crate::forced::{self, Scored};
use infr_llama::seam::ForcedOn;
use infr_llama::tolerance::gate::{self, Comparison, EmulatedOutcome, GateMode};
use infr_llama::tolerance::offsets::OffsetPhase;
use infr_llama::tolerance::shadow::{
    evaluate_prompt, ShadowBound, ShadowClass, ShadowFailure, ShadowVerdict,
};
use infr_llama::tolerance::PathClass::{self, Int8};

/// The planted scale factors of the target's `ffn_down` (the last weight its FFN output passes
/// through), coarse to fine. The fault the Int8 phases are required to catch is the `fine` factor
/// each test passes in, which sits among them.
const FACTORS: [f32; 6] = [2.0, 1.5, 1.25, 1.10, 1.05, BLOCK_SCALE];
/// How many of a phase's rows are printed, the largest margin first.
const WORST_ROWS: usize = 3;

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

    /// Whether the verdict fails `kl_max` in a phase of class `class` (`None`: any class).
    fn fails_kl_max(&self, floor: bool, class: Option<ShadowClass>) -> bool {
        let verdict = self.verdict(floor);
        verdict.structured_failures().iter().any(|f| match f {
            ShadowFailure::Numeric {
                phase,
                metric: "kl_max",
                ..
            } => class.is_none_or(|c| {
                verdict
                    .phases()
                    .iter()
                    .any(|p| p.phase.name() == *phase && p.bound.class == c)
            }),
            _ => false,
        })
    }

    /// The worst `kl_max` margin of the prompt over its phases and rows (KL over `max(bound,
    /// floor)`, or over the bound alone without the floor), and printed lines for the worst rows.
    fn margins(&self, label: &str, pi: usize) -> f64 {
        let mut worst = 0.0f64;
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
            let mut rows: Vec<(usize, f64, f64, Option<String>, f64)> = gpu
                .kl_rows
                .iter()
                .map(|&(pos, kl)| {
                    let f = self.floor.phase(phase).get(&pos);
                    let floor = f.map_or(0.0, |f| f.kl);
                    let limit = if takes_floor && floor.is_finite() {
                        bound.max(floor)
                    } else {
                        bound
                    };
                    let pair = f.map(|f| format!("{:?}/{:?}", f.pair.0, f.pair.1));
                    (pos, kl, floor, pair, kl / limit)
                })
                .collect();
            rows.sort_by(|a, b| b.4.total_cmp(&a.4));
            let used = match self.verdict(true) {
                ShadowVerdict::Pass { phases, .. } | ShadowVerdict::Fail { phases, .. } => phases
                    .into_iter()
                    .find(|p| p.phase == phase)
                    .map(|p| p.floor)
                    .unwrap_or_default(),
                ShadowVerdict::NotEmulated(why) => panic!("{why}"),
            };
            // The rows the floor-off gate fails, the rows the gate with the floor fails, and the
            // difference: what the floor hides of this fault.
            let over_bound = rows.iter().filter(|r| r.1 > bound).count();
            let over_limit = rows.iter().filter(|r| r.4 > 1.0).count();
            println!(
                "PLANTED_SHADOW {label} prompt {pi} {phase:?} class={class} bound={bound:.4e} \
                 lifted={}/{} saved={} max_floor/bound={:.2} rows_over_bound={over_bound} \
                 rows_over_limit={over_limit} rows_hidden_by_floor={}",
                used.lifted,
                used.rows,
                used.saved,
                used.max_ratio,
                over_bound.saturating_sub(over_limit)
            );
            for (pos, kl, floor, pair, margin) in rows.iter().take(WORST_ROWS) {
                println!(
                    "PLANTED_SHADOW {label} prompt {pi} {phase:?} pos={pos} kl={kl:.4e} \
                     floor={floor:.4e} set_by={} limit={:.4e} margin={margin:.3}",
                    pair.as_deref().unwrap_or("-"),
                    bound.max(*floor),
                );
            }
            worst = worst.max(rows.first().map_or(0.0, |r| r.4));
        }
        worst
    }
}

/// Whether any prompt's verdict fails `kl_max` in a phase of class `class` (`None`: any class).
/// The Int8 phases are the ones the floor was extended to; a run's other phases (here an
/// F16-operand prefill, whose bound is far tighter) catch a fault with or without it.
fn caught(ps: &[Prompt], floor: bool, class: Option<ShadowClass>) -> bool {
    ps.iter().any(|p| p.fails_kl_max(floor, class))
}

/// Score the clean copy and each planted scale of `t`'s `ffn_down` on `run`, floor on and off; the
/// Int8 phases must catch the scale `fine` with the floor on.
///
/// The check that no fault the floor-off verdict catches is lost to the floor cannot go red from
/// the test's own inputs: the floor only raises a row's limit, so a run where it lifts a row above
/// a planted fault's distance is what would turn it red, and the device this was measured on lifts
/// none. It is the check to read on a device where the floor exceeds the bound.
fn demonstrate_shadow(t: &Target, run: (&str, PathClass), fine: f32) {
    let Some(clean) = open_clean(t) else {
        return;
    };
    let device = match forced::resident_device_beside_copy_for(t.key, clean.bytes) {
        Some(d) => d,
        None => return,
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
        let m_on = p.margins(&format!("model={} device={device} fault=clean", t.key), pi);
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
        let int8 = Some(ShadowClass::Int8);
        let (on, off) = (caught(&ps, true, int8), caught(&ps, false, int8));
        for (pi, p) in ps.iter().enumerate() {
            p.margins(&label, pi);
        }
        println!(
            "PLANTED_SHADOW {label} caught_int8_floor_on={on} caught_int8_floor_off={off} \
             caught_any_floor_on={} caught_any_floor_off={}",
            caught(&ps, true, None),
            caught(&ps, false, None)
        );
        if off && !on {
            lost.push(factor);
        }
        if on {
            smallest_on = Some(factor);
        }
        if off {
            smallest_off = Some(factor);
        }
        if factor == fine {
            fine_caught = on;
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
    demonstrate_shadow(&QWEN3, ("gpu", Int8), 1.10);
}

/// Llama-3.2-1B-Instruct Q4_K_M, the same.
#[test]
#[ignore = "needs Llama-3.2-1B-Instruct Q4_K_M and a Vulkan GPU"]
fn gpu_planted_shadow_int8_llama32() {
    demonstrate_shadow(&LLAMA32, ("gpu", Int8), 1.10);
}

/// ERNIE-4.5-0.3B Q4_K_M, the model whose Int8 decode overran its limit on the RX 7900 XTX
/// (`B-PLAN23-S7-FINDINGS`) and the cell where the floor lifts a row far above the bound there.
#[test]
#[ignore = "needs ERNIE-4.5-0.3B Q4_K_M and a Vulkan GPU"]
fn gpu_planted_shadow_int8_ernie_q4() {
    demonstrate_shadow(&ERNIE_Q4, ("gpu", Int8), 1.10);
}
