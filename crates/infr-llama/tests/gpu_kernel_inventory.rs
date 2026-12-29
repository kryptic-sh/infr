//! The kernel inventory of the binding cells: every kernel each phase of each cell
//! dispatches, by stem, with the ops that dispatched it and how often, and the kernels dispatched
//! under no op, under each lane layout of the int8 GEMV. It lists the shadow verdicts and does
//! not judge them: it fails when a run could not be made, scored or emulated, when a report lacks
//! what the run must have recorded, and when the layouts did not dispatch different decode builds.
//! `docs/testing/gpu-tolerance/precision-and-op-tap.md`, "The kernel inventory", says how to read and run it.
//!
//! The runs are the gate's own ([`gate::evaluate_with`]), so the shadow verdicts and known-defect
//! lines of the cells are printed too.
//!
//! Run: `INFR_DEV=Vulkan0 cargo nextest run -p infr-llama --release --test gpu_kernel_inventory
//! --run-ignored all --test-threads 1 --no-capture`

#![cfg(not(target_os = "macos"))]

#[expect(
    dead_code,
    unused_imports,
    reason = "this program uses a part of the shared module"
)]
#[path = "support/forced.rs"]
mod forced;

use infr_core::precision::{
    DispatchCounts, DispatchSite, GraphForwards, Phase, PrecisionReport, UnplacedSite,
};
use infr_llama::SeamModel;
use infr_llama::seam::ForcedOn;
use infr_llama::tolerance::gate::{self, Comparison, GateMode, Reference, Scored};
use infr_llama::tolerance::offsets::OffsetPhase;
use infr_llama::tolerance::shadow::{ShadowClass, ShadowRunOutcome};
use infr_llama::tolerance::{PathClass, RunScore};
use std::collections::{BTreeMap, BTreeSet};
use std::sync::Arc;

/// The models of the binding cells, each with the phase of its cells: the cell is that phase of
/// prompt 0 under each of [`RUNS`].
const MODELS: &[(&str, &str)] = &[("ernie-0.3b-q4", "decode"), ("gemma3-1b", "first")];

/// The gate runs of each binding cell, each a [`gate::GPU_CONFIGS`] name.
const RUNS: &[(&str, PathClass)] = &[("gpu", PathClass::Int8), ("gpu-ub32", PathClass::Int8)];

/// The width under which the int8 GEMV takes its four-output build by default: the generic
/// default of `mmv_mrow.o4_max_in_f`, which [`device_layout`] holds it to.
const DEFAULT_MAX_IN_F: &str = "2048";

/// A lane layout of the int8 GEMV: its name and the values it pins `mmv_mrow.o4_all_widths` and
/// `mmv_mrow.o4_max_in_f` to. Every layout pins both, since an integrated GPU's default turns the
/// first on, under which the second reads nothing.
struct Layout {
    name: &'static str,
    all_widths: &'static str,
    max_in_f: &'static str,
}

const ALL_WIDTHS: &str = "mmv_mrow.o4_all_widths";
const MAX_IN_F: &str = "mmv_mrow.o4_max_in_f";

const LAYOUTS: &[Layout] = &[
    Layout {
        name: "mixed",
        all_widths: "false",
        max_in_f: DEFAULT_MAX_IN_F,
    },
    Layout {
        name: "all four-output",
        all_widths: "true",
        max_in_f: DEFAULT_MAX_IN_F,
    },
    Layout {
        name: "all two-output",
        all_widths: "false",
        max_in_f: "0",
    },
];

/// Whether a resolved parameter's source is the shipped tuning: its generic default or a
/// built-in row. A setting, the environment and a tuning file name themselves otherwise.
fn is_shipped(source: &str) -> bool {
    ["default", "row ", "device row "]
        .iter()
        .any(|from| source.starts_with(from))
}

/// The layout the device runs with nothing pinned. Fails when the user's tuning (a setting, the
/// environment or a tuning file) sets either parameter: the run would then not say what the
/// device's own default is.
fn device_layout() -> String {
    let vk = infr_vulkan::VulkanBackend::new_with(Arc::new(forced::env_cfg()))
        .unwrap_or_else(|e| panic!("{e:#}"));
    let param = |key: &str| {
        let p = vk
            .tuning_report()
            .params
            .iter()
            .find(|p| p.key == key)
            .unwrap_or_else(|| panic!("no tuning parameter {key}"));
        assert!(
            is_shipped(&p.source),
            "{key} is set by the user ({}); this test sets each layout itself",
            p.source
        );
        p
    };
    let (all, max) = (param(ALL_WIDTHS), param(MAX_IN_F));
    assert_eq!(max.rule, DEFAULT_MAX_IN_F, "{MAX_IN_F}'s generic default");
    let name = LAYOUTS
        .iter()
        .find(|l| l.all_widths == all.value && (all.value == "true" || l.max_in_f == max.value))
        .map_or("none of the three", |l| l.name);
    format!(
        "{name} ({ALL_WIDTHS}={}, {MAX_IN_F}={})",
        all.value, max.value
    )
}

/// The int8 multi-row GEMV builds the decode of `report` dispatched.
fn decode_gemvs(report: &PrecisionReport) -> BTreeSet<&'static str> {
    report
        .decode
        .dispatched
        .keys()
        .map(|s| s.kernel)
        .filter(|k| k.starts_with("native_mmv_mrow"))
        .collect()
}

/// Fails unless every layout dispatched int8 GEMVs in decode and no two the same set of builds:
/// a layout whose pins changed nothing would list another layout's kernels as its own. Decode
/// only: past 8 rows the prefill takes the `_m16` build before either parameter is read.
fn check_layouts_differ(what: &str, layouts: &[(&str, BTreeSet<&str>)]) {
    for (i, (name, gemvs)) in layouts.iter().enumerate() {
        assert!(
            !gemvs.is_empty(),
            "{what}: {name} ran no int8 GEMV in decode"
        );
        for (other, theirs) in &layouts[i + 1..] {
            assert!(
                gemvs != theirs,
                "{what}: {name} and {other} dispatched the same decode GEMVs, {gemvs:?}"
            );
        }
    }
}

/// Prints one phase of a run: each kernel, the ops that dispatched it, and how many dispatches,
/// apart for the ops the precision report classifies and the ones it does not.
fn print_phase(classified: &DispatchCounts, unclassified: &DispatchCounts) {
    let mut kernels: BTreeMap<(&str, &str), (BTreeSet<&str>, u64)> = BTreeMap::new();
    for (filed, counts) in [("classified", classified), ("unclassified", unclassified)] {
        for (site, n) in counts {
            let e = kernels.entry((site.kernel, filed)).or_default();
            e.0.insert(site.op);
            e.1 += n;
        }
    }
    for ((kernel, filed), (ops, n)) in kernels {
        let ops = ops.into_iter().collect::<Vec<_>>().join(" ");
        println!("    {kernel}: {n} dispatches, {filed} ops {ops}");
    }
}

/// Fails unless `report` holds what a replayed forced run records: dispatches of classified and of
/// unclassified ops in both phases, a forward for every decode step, and for every decode step the
/// position advance that only the decode replay recorder dispatches.
fn check_recorded(what: &str, report: &PrecisionReport) {
    for phase in [Phase::Prefill, Phase::Decode] {
        let p = report.phase(phase);
        assert!(
            !p.dispatched.is_empty() && !p.unclassified.is_empty(),
            "{what}: the {phase:?} phase recorded no dispatch of a classified or of an \
             unclassified op"
        );
    }
    // A forced run records each step afresh, so fewer advances than steps means some step ran
    // without the replay.
    let advances: u64 = report
        .unplaced
        .iter()
        .filter(|(s, _)| s.kernel == "params_advance" && s.phase == Some(Phase::Decode))
        .map(|(_, &n)| n)
        .sum();
    assert!(
        advances >= u64::try_from(gate::N_DECODE).expect("a few steps"),
        "{what}: {advances} params_advance in decode for {} steps, so not every step was replayed",
        gate::N_DECODE
    );
    let steps: u32 = report.decode.graph_forwards.values().map(|f| f.run).sum();
    assert!(
        steps >= u32::try_from(gate::N_DECODE).expect("a few steps"),
        "{what}: {steps} decode forwards recorded for {} steps",
        gate::N_DECODE
    );
}

/// Every kernel `report` recorded: per phase, then those under no op.
fn print_inventory(what: &str, cell_phase: &str, report: &PrecisionReport) {
    let canvas = &report.denoise;
    assert!(
        canvas.dispatched.is_empty() && canvas.unclassified.is_empty(),
        "{what}: the inventory lists no canvas denoise, and the run recorded one"
    );
    for (phase, name) in [(Phase::Prefill, "prefill"), (Phase::Decode, "decode")] {
        let p = report.phase(phase);
        let cell = match (cell_phase, phase) {
            ("first", Phase::Prefill) | ("decode", Phase::Decode) => " (the cell's phase)",
            _ => "",
        };
        let class = match phase {
            Phase::Prefill => ShadowClass::for_phase(report, OffsetPhase::First),
            Phase::Decode => ShadowClass::for_phase(report, OffsetPhase::Decode),
            Phase::Denoise => unreachable!("the inventory lists no canvas denoise"),
        };
        println!("  {what}, {name}{cell}, class {class}:");
        print_phase(&p.dispatched, &p.unclassified);
    }
    println!("  {what}, under no op of a phase:");
    for (site, n) in &report.unplaced {
        let phase = site
            .phase
            .map_or_else(|| "no phase".into(), |p| format!("{p:?}"));
        let op = site.op.unwrap_or("no op");
        println!("    {}: {n} dispatches, {phase}, {op}", site.kernel);
    }
}

/// Fails unless the run scored its prompt against the f32 reference and was emulated: otherwise it
/// has no verdict to list, which would read as a run with nothing unexpected.
fn check_outcome(what: &str, prompts: &[Option<Scored>], shadow: Option<&ShadowRunOutcome>) {
    assert!(
        matches!(prompts, [Some(_)]),
        "{what}: the run's rows could not be scored"
    );
    assert!(
        shadow.is_some_and(|s| s.emulated_prompts == 1),
        "{what}: the run was not emulated, so it has no shadow verdict: {:?}",
        shadow.map(|s| &s.prompts)
    );
}

/// Prints the run's own shadow verdicts, and apart from them the run-level near-tie minimum, which
/// one prompt cannot meet and which says nothing about the cell.
fn print_verdicts(what: &str, shadow: &ShadowRunOutcome) {
    let known = &shadow.known_defects;
    let unexpected: Vec<&String> = known
        .unexpected_bound_failures
        .iter()
        .chain(&known.unexpected_not_emulated)
        .collect();
    println!("== shadow: {what}: {} UNEXPECTED", unexpected.len());
    for f in unexpected {
        println!("    UNEXPECTED {f}");
    }
    for f in &shadow.vacuity_failures {
        println!("    not a verdict on the cell (prompt 0 alone): {f}");
    }
}

/// A report holding what a replayed run records, and the same without the replay recorder's
/// dispatch, which is refused.
#[test]
fn an_inventory_without_the_replay_recorders_dispatch_is_refused() {
    let site = |kernel| DispatchSite {
        graph: 1,
        index: 0,
        op: "Linear",
        kernel,
    };
    let mut report = PrecisionReport::default();
    for phase in [Phase::Prefill, Phase::Decode] {
        report.add_dispatches(phase, true, site("native_mmv_mrow_q4k_m4"), 1);
        report.add_dispatches(phase, false, site("rmsnorm"), 1);
    }
    report.decode.graph_forwards.insert(
        1,
        GraphForwards {
            run: u32::try_from(gate::N_DECODE).expect("a few steps"),
            replayed: Vec::new(),
        },
    );
    let refused =
        |r: &PrecisionReport| std::panic::catch_unwind(|| check_recorded("r", r)).is_err();
    assert!(refused(&report), "a report with no params_advance passed");
    let advance = UnplacedSite {
        phase: Some(Phase::Decode),
        op: None,
        kernel: "params_advance",
    };
    let steps = u64::try_from(gate::N_DECODE).expect("a few steps");
    report.add_unplaced(advance, steps - 1);
    assert!(
        refused(&report),
        "a report with a step short of params_advance passed"
    );
    report.add_unplaced(advance, 1);
    assert!(!refused(&report));
}

/// A run with an unscored row, with no shadow outcome or not emulated is refused.
#[test]
fn a_run_without_a_score_or_a_shadow_verdict_is_refused() {
    let scored = || {
        Some(Scored {
            first: RunScore::new(0.0),
            prefill: RunScore::new(0.0),
            decode: RunScore::new(0.0),
            denoise: RunScore::new(0.0),
        })
    };
    let not_emulated = ShadowRunOutcome::finalize("gpu", Vec::new(), true);
    let mut emulated = not_emulated.clone();
    emulated.emulated_prompts = 1;
    let refused = |p: &[Option<Scored>], s: Option<&ShadowRunOutcome>| {
        std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| check_outcome("r", p, s))).is_err()
    };
    assert!(!refused(&[scored()], Some(&emulated)));
    assert!(refused(&[None], Some(&emulated)), "unscored rows passed");
    assert!(refused(&[], Some(&emulated)), "a run with no prompt passed");
    assert!(refused(&[scored()], None), "no shadow outcome passed");
    assert!(
        refused(&[scored()], Some(&not_emulated)),
        "a run that was not emulated passed"
    );
}

/// Layouts that dispatched the same builds, or none, are refused.
#[test]
fn layouts_that_dispatch_the_same_decode_gemvs_are_refused() {
    let set = |k: &[&'static str]| k.iter().copied().collect::<BTreeSet<_>>();
    let refused = |l: &[(&str, BTreeSet<&str>)]| {
        std::panic::catch_unwind(|| check_layouts_differ("r", l)).is_err()
    };
    assert!(!refused(&[("a", set(&["x"])), ("b", set(&["x", "y"]))]));
    assert!(refused(&[("a", set(&["x"])), ("b", set(&["x"]))]));
    assert!(refused(&[("a", set(&[]))]));
}

#[test]
#[ignore = "requires a Vulkan GPU and the cached ERNIE-4.5-0.3B and gemma-3-1b Q4_K_M"]
fn list_the_kernels_of_the_binding_cells() {
    let cache = forced::ref_cache();
    for &(key, cell_phase) in MODELS {
        // A missing model or device fails: an inventory that skipped would look complete.
        let case = forced::open_case(key).unwrap_or_else(|| panic!("{key} is not in the HF cache"));
        let device = forced::resident_device_for(key, case.bytes)
            .unwrap_or_else(|| panic!("no Vulkan device with the room for {key}"));
        let own = device_layout();
        println!("== {device}: the device's default lane layout is {own}");
        let path = forced::find_model(key).expect("the case just opened");
        let mut reference_case = forced::reference_case(&case);
        reference_case.prompts.truncate(1);
        let reference = match cache {
            Some(c) => Reference::cached(&reference_case, c),
            None => Reference::new(&reference_case),
        }
        .unwrap_or_else(|e| panic!("{e:#}"));
        // Per run, the decode GEMVs each layout dispatched.
        let mut gemvs: BTreeMap<String, Vec<(&str, BTreeSet<&str>)>> = BTreeMap::new();
        for layout in LAYOUTS {
            let _guard = forced::watchdog(
                &format!("the {key} inventory, {}", layout.name),
                forced::GATE_TIMEOUT,
            );
            let mut ec = forced::env_cfg();
            ec.kernels.vulkan.tune.pin(ALL_WIDTHS, layout.all_widths);
            ec.kernels.vulkan.tune.pin(MAX_IN_F, layout.max_in_f);
            let layout = layout.name;
            let model = SeamModel::load_with(&path, None, Arc::new(ec)).expect("model load");
            let mut test = gate::Case::of_model(model).expect("the model's prompts");
            test.prompts.truncate(1);
            let cmp = Comparison {
                key,
                table: forced::table_name(key),
                reference: &reference,
                test: &test,
                on: ForcedOn::Vulkan,
                emulated: true,
                gate_mode: GateMode::TableWithShadow,
            };
            let mut reports = Vec::new();
            let evaluation = gate::evaluate_with(
                &cmp,
                RUNS,
                |_, name, run, _| {
                    reports.push((
                        name.to_string(),
                        run.device_arch,
                        run.device_driver.clone(),
                        run.precision.clone(),
                    ));
                },
                &mut |e| println!("{e}"),
            )
            .unwrap_or_else(|e| panic!("{e:#}"));
            assert_eq!(reports.len(), RUNS.len(), "a run of {key} was not made");
            println!("== inventory: {device}, layout {layout}, {key} prompt 0");
            for (name, arch, driver, report) in reports {
                let what = format!("{key} {name} ({arch:?}, {driver:?}), {layout}");
                let report = report.expect("a Vulkan run reports its precision");
                print_inventory(&what, cell_phase, &report);
                check_recorded(&what, &report);
                gemvs
                    .entry(name)
                    .or_default()
                    .push((layout, decode_gemvs(&report)));
            }
            // The cells' shadow verdicts, listed and not judged. The gate's own known-defect
            // lines above count the run-level near-tie minimum as UNEXPECTED too.
            for o in &evaluation.runs {
                let what = format!("{device}, layout {layout}, {key} {}", o.name);
                check_outcome(&what, &o.prompts, o.shadow.as_ref());
                print_verdicts(&what, o.shadow.as_ref().expect("checked"));
            }
        }
        for (name, layouts) in &gemvs {
            check_layouts_differ(&format!("{key} {name}"), layouts);
        }
    }
}

/// Only the generic default and the built-in rows count as the device's own tuning.
#[test]
fn a_parameter_the_user_set_is_not_the_devices_own() {
    for own in ["default", "default; a note", "row x", "device row x"] {
        assert!(is_shipped(own), "{own}");
    }
    for set in [
        "tuning file /t.toml row t",
        "tuning file /t.toml device row t",
        "INFR_TUNE",
        "--set",
        "config file",
        "code",
    ] {
        assert!(!is_shipped(set), "{set}");
    }
}
