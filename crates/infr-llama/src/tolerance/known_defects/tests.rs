use super::*;
use crate::EngineConfig;
use crate::tolerance::gate::{Scored, gpu_config};
use crate::tolerance::metrics::{RowScore, RunScore};
use crate::tolerance::shadow::{ShadowRunOutcome, evaluate_prompt};
use infr_core::precision::{
    Acc, Act, DispatchTag, Int8Act, Int8Block, Int8Quant, Int8Variant, Math, MinSum, OpRole, Part,
    Phase, Precision, PrecisionReport, QRound, ScaleType, Weight,
};
use std::collections::BTreeSet;

pub(super) const Q8_PLAIN: Int8Quant = Int8Quant {
    block: Int8Block::B32,
    variant: Int8Variant::Plain,
    scale: ScaleType::F16,
    rounding: QRound::TiesEven,
};

pub(super) fn linear_tag(phase: Phase, index: u32, act: Act, kernel: &'static str) -> DispatchTag {
    DispatchTag {
        phase,
        role: OpRole::Linear,
        op: "Linear",
        graph: 1,
        index,
        part: Part::Whole,
        prec: Some(Precision::Linear {
            act,
            weight: match act {
                Act::Int8 { .. } => Weight::Int8Codes {
                    min: MinSum::Stored,
                },
                Act::F16 => Weight::F16 { exact: false },
                _ => Weight::Widened,
            },
            acc: match act {
                Act::Int8 { .. } => Acc::I32,
                _ => Acc::F32,
            },
        }),
        rounds: None,
        kv: None,
        kernel,
        router_row: false,
        order: None,
    }
}

fn make_run_score(n: usize, kl: f64, near_tie: f64, miss_margin: Option<f64>) -> RunScore {
    let mut rs = RunScore::new(near_tie);
    for i in 0..n {
        let (agree, margin) = match (i == 0, miss_margin) {
            (true, Some(m)) => (false, m),
            _ => (true, near_tie + 1.0),
        };
        rs.add(
            i,
            &RowScore {
                kl,
                topk_cos: 1.0,
                logit_dev: 0.0,
                top1_agrees: agree,
                margin,
                ref_top1_rank: if agree { 0 } else { 1 },
            },
        );
    }
    rs
}

fn make_scored(
    near_first: f64,
    near_prefill: f64,
    near_decode: f64,
    kl_first: f64,
    kl_prefill: f64,
    kl_decode: f64,
    prefill_miss: Option<f64>,
) -> Scored {
    Scored {
        first: make_run_score(2, kl_first, near_first, None),
        prefill: make_run_score(20, kl_prefill, near_prefill, prefill_miss),
        decode: make_run_score(20, kl_decode, near_decode, None),
        denoise: RunScore::new(near_decode),
    }
}

fn repo_backlog_dir() -> std::path::PathBuf {
    std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../../docs/backlog")
}

fn repo_backlog_readme() -> String {
    let path = repo_backlog_dir().join("README.md");
    std::fs::read_to_string(&path)
        .unwrap_or_else(|e| panic!("failed to read {}: {e}", path.display()))
}

#[test]
fn known_defects_table_is_valid_and_references_open_backlog_entries() {
    assert!(
        !KNOWN_DEFECTS.is_empty(),
        "KNOWN_DEFECTS should contain the tracked findings"
    );
    let errs = validate_table(KNOWN_DEFECTS, &repo_backlog_readme());
    assert!(
        errs.is_empty(),
        "KNOWN_DEFECTS validation failed:\n  {}",
        errs.join("\n  ")
    );
}

#[test]
fn the_backlog_list_and_the_item_files_match() {
    let listed = open_backlog_ids(&repo_backlog_readme());
    let files: std::collections::BTreeSet<String> = std::fs::read_dir(repo_backlog_dir())
        .expect("docs/backlog is readable")
        .map(|e| e.expect("directory entry").file_name())
        .filter_map(|f| f.to_str()?.strip_suffix(".md").map(str::to_string))
        .filter(|name| name != "README")
        .collect();
    assert!(!files.is_empty(), "no item files found");
    assert_eq!(
        listed, files,
        "docs/backlog/README.md lists one line per item file"
    );

    let readme = repo_backlog_readme();
    let mut seen = std::collections::BTreeSet::new();
    for line in readme.lines() {
        let Some(entry) = line.strip_prefix("- [") else {
            continue;
        };
        let (title, link) = entry.rsplit_once("](").expect("a list line links its item");
        let (name, _) = link
            .split_once(".md)")
            .expect("a list line links a .md file");
        assert!(seen.insert(name), "{name} is listed twice");
        let item = std::fs::read_to_string(repo_backlog_dir().join(format!("{name}.md")))
            .expect("the listed item is readable");
        assert_eq!(
            item.lines().next(),
            Some(format!("# {title}").as_str()),
            "{name}: the list and the item file give different titles"
        );
    }
}

#[test]
fn planted_closed_backlog_id_fails_table_validation() {
    let valid_entry = KnownDefect {
        id: "planted-backlog-check",
        backlog: "planted-test",
        model: "Qwen3-0.6B-Q4_K_M.gguf",
        config: "gpu",
        scope: DeviceScope::Any,
        route: DefectRoute::Int8,
        matcher: DefectMatch::MixedPhase {
            phase: "decode",
            linear_math: &["F32", "Int8/b32"],
        },
        note: "test entry",
    };
    let open_list = "## Tolerance\n\n- [An open item](planted-test.md)\n";
    assert_eq!(
        validate_table(&[valid_entry], open_list),
        Vec::<String>::new()
    );

    // A closed item's line is gone; a mention in prose does not keep it open.
    for closed_list in [
        "## Tolerance\n\n- [Another item](other.md)\n",
        "Once [an item](planted-test.md) was here.\n\n- [Another item](other.md)\n",
    ] {
        let errs = validate_table(&[valid_entry], closed_list);
        assert!(
            errs.iter().any(|e| e.contains("planted-test")),
            "expected a missing backlog item error, got {errs:?}"
        );
    }

    // Bad model, bad config, unsorted/same-class math, non-positive numeric, and broken
    // NotEmulated excuses are all rejected.
    let bad_entries = [
        KnownDefect {
            id: "bad-model",
            model: "no-such-model.gguf",
            ..valid_entry
        },
        KnownDefect {
            id: "bad-config",
            config: "gpu-nonexistent",
            ..valid_entry
        },
        KnownDefect {
            id: "unsorted-math",
            matcher: DefectMatch::MixedPhase {
                phase: "decode",
                linear_math: &["Int8/b32", "F32"],
            },
            ..valid_entry
        },
        KnownDefect {
            id: "same-class-math",
            matcher: DefectMatch::MixedPhase {
                phase: "decode",
                linear_math: &["Int8/b32", "Int8/b32-outlier"],
            },
            ..valid_entry
        },
        KnownDefect {
            id: "bad-numeric",
            matcher: DefectMatch::Numeric {
                prompts: &[0],
                phase: "decode",
                metric: "kl_max",
                max_measured: 0.0,
            },
            ..valid_entry
        },
        KnownDefect {
            id: "empty-numeric-prompts",
            matcher: DefectMatch::Numeric {
                prompts: &[],
                phase: "decode",
                metric: "kl_max",
                max_measured: 1e-2,
            },
            ..valid_entry
        },
        KnownDefect {
            id: "duplicate-numeric-prompts",
            matcher: DefectMatch::Numeric {
                prompts: &[0, 0],
                phase: "decode",
                metric: "kl_max",
                max_measured: 1e-2,
            },
            ..valid_entry
        },
        KnownDefect {
            id: "bad-not-emulated",
            matcher: DefectMatch::NotEmulated {
                reason_contains: "inconsistent dispatch",
            },
            ..valid_entry
        },
        KnownDefect {
            id: "bad-not-emulated-inconsistent-display",
            matcher: DefectMatch::NotEmulated {
                reason_contains: "disagree with what wrote their inputs",
            },
            ..valid_entry
        },
    ];
    for bad in bad_entries {
        let errs = validate_table(&[bad], open_list);
        assert!(
            !errs.is_empty(),
            "expected validation failure for {}",
            bad.id
        );
    }

    // Overlapping Numeric prompt lists on the same (model, config, scope, phase, metric) are
    // rejected; disjoint prompt lists are allowed.
    let numeric_p0 = KnownDefect {
        id: "numeric-p0",
        matcher: DefectMatch::Numeric {
            prompts: &[0, 1],
            phase: "decode",
            metric: "kl_max",
            max_measured: 1e-2,
        },
        ..valid_entry
    };
    let numeric_p1_overlap = KnownDefect {
        id: "numeric-p1-overlap",
        matcher: DefectMatch::Numeric {
            prompts: &[1, 2],
            phase: "decode",
            metric: "kl_max",
            max_measured: 5e-3,
        },
        ..valid_entry
    };
    let numeric_p2_disjoint = KnownDefect {
        id: "numeric-p2-disjoint",
        matcher: DefectMatch::Numeric {
            prompts: &[2],
            phase: "decode",
            metric: "kl_max",
            max_measured: 5e-3,
        },
        ..valid_entry
    };
    assert!(
        !validate_table(&[numeric_p0, numeric_p1_overlap], open_list).is_empty(),
        "expected validation failure for overlapping Numeric prompts"
    );
    assert!(
        validate_table(&[numeric_p0, numeric_p2_disjoint], open_list).is_empty(),
        "disjoint Numeric prompts on the same cell must validate cleanly"
    );
}

#[test]
fn known_defect_matches_exact_mixing_signature_and_rejects_different_mix() {
    let table = [KnownDefect {
        id: "test-decode-mix",
        backlog: "mixed-precision-phases",
        model: "Qwen3-0.6B-Q4_K_M.gguf",
        config: "gpu",
        scope: DeviceScope::Any,
        route: DefectRoute::Int8,
        matcher: DefectMatch::MixedPhase {
            phase: "decode",
            linear_math: &["F32", "Int8/b32"],
        },
        note: "exact F32 + Int8/b32 decode mix",
    }];

    let int8_act = Act::Int8 {
        quant: Q8_PLAIN,
        fused: false,
    };
    let exact_mix_report = PrecisionReport::from_tags(
        &[
            linear_tag(Phase::Prefill, 0, int8_act, "native_gemm_mmq_q4k"),
            linear_tag(Phase::Decode, 0, Act::F32, "native_q4k_rm2_reg"),
            linear_tag(Phase::Decode, 1, int8_act, "native_mmv_mrow_q4k"),
        ],
        &[],
        &[],
    );
    let scores = make_scored(1.50, 1.50, 1.50, 1e-4, 1e-4, 1e-4, None);
    let verdict = evaluate_prompt(&exact_mix_report, &scores, &scores, None, None);
    assert!(verdict.is_fail());

    let rep = evaluate_run(
        &table,
        "Qwen3-0.6B-Q4_K_M.gguf",
        "gpu",
        &RunEnv::coopmat(),
        &[(0, verdict)],
        &[],
    );
    assert_eq!(rep.matched_known.len(), 1);
    assert!(
        rep.matched_known[0]
            .summary()
            .contains("known, mixed-precision-phases")
    );
    assert!(
        rep.unexpected_failures.is_empty(),
        "{:?}",
        rep.unexpected_failures
    );
    assert!(rep.stale_defects.is_empty(), "{:?}", rep.stale_defects);

    // A DIFFERENT mix (adding F16-operand into decode) must NOT match and must trigger both an
    // unexpected failure AND staleness on the original entry.
    let different_mix_report = PrecisionReport::from_tags(
        &[
            linear_tag(Phase::Prefill, 0, int8_act, "native_gemm_mmq_q4k"),
            linear_tag(Phase::Decode, 0, Act::F32, "native_q4k_rm2_reg"),
            linear_tag(Phase::Decode, 1, Act::F16, "native_gemm_warp_q4k"),
            linear_tag(Phase::Decode, 2, int8_act, "native_mmv_mrow_q4k"),
        ],
        &[],
        &[],
    );
    let verdict_diff = evaluate_prompt(&different_mix_report, &scores, &scores, None, None);
    let rep_diff = evaluate_run(
        &table,
        "Qwen3-0.6B-Q4_K_M.gguf",
        "gpu",
        &RunEnv::coopmat(),
        &[(0, verdict_diff)],
        &[],
    );
    assert!(rep_diff.matched_known.is_empty());
    assert_eq!(rep_diff.unexpected_failures.len(), 1);
    assert_eq!(rep_diff.stale_defects.len(), 1);
}

/// With per-row limits the failing row with the largest ratio is not always the one with the
/// largest KL: a defect's `max_measured` must hold the largest failing KL, so the larger
/// failure cannot hide behind a row that merely failed by more of its own limit.
#[test]
fn known_numeric_defect_is_held_to_the_largest_failing_row_under_per_row_floors() {
    use crate::tolerance::order_floor::OrderFloor;
    use infr_cpu::emulation::SumOrder;
    let table = [KnownDefect {
        id: "test-decode-kl",
        backlog: "shadow-gate-findings",
        model: "Qwen3-0.6B-Q4_K_M.gguf",
        config: "gpu-kv-q8-float",
        scope: DeviceScope::CoopmatOnly,
        route: DefectRoute::Other,
        matcher: DefectMatch::Numeric {
            prompts: &[0],
            phase: "decode",
            metric: "kl_max",
            max_measured: 7.0e-3,
        },
        note: "bounded kl_max",
    }];
    let f32_report = PrecisionReport::from_tags(
        &[
            linear_tag(Phase::Prefill, 0, Act::F32, "native_gemm_fma"),
            linear_tag(Phase::Decode, 0, Act::F32, "native_q4k"),
        ],
        &[],
        &[],
    );
    let rows = |kls: &[(usize, f64)]| {
        let mut rs = RunScore::new(0.25);
        for i in 0..20 {
            let kl = kls.iter().find(|&&(p, _)| p == i).map_or(0.0, |&(_, k)| k);
            rs.add(
                i,
                &RowScore {
                    kl,
                    topk_cos: 1.0,
                    logit_dev: 0.0,
                    top1_agrees: true,
                    margin: 1.0,
                    ref_top1_rank: 0,
                },
            );
        }
        rs
    };
    let scored = |kls: &[(usize, f64)]| Scored {
        first: make_run_score(2, 0.0, 0.25, None),
        prefill: make_run_score(20, 0.0, 0.25, None),
        decode: rows(kls),
        denoise: RunScore::new(0.25),
    };
    let off = scored(&[]);
    // Row 0 has no floor and fails at 6.0e-3 (the larger ratio); row 1's floor is 8.0e-3 and
    // it fails at `row_1`, the larger KL.
    let order_floor = OrderFloor::from_pairs([(
        (SumOrder::Forward, SumOrder::Reversed),
        &scored(&[(1, 8.0e-3)]),
    )]);
    let report = |row_1: f64| {
        let gpu = scored(&[(0, 6.0e-3), (1, row_1)]);
        let v = evaluate_prompt(&f32_report, &gpu, &off, None, Some(&order_floor));
        evaluate_run(
            &table,
            "Qwen3-0.6B-Q4_K_M.gguf",
            "gpu-kv-q8-float",
            &RunEnv::coopmat(),
            &[(0, v)],
            &[],
        )
    };
    // 9.0e-3 is over the defect's 7.0e-3 ceiling and over row 1's floor: not excused.
    let worse = report(9.0e-3);
    assert!(worse.matched_known.is_empty(), "{:?}", worse.matched_known);
    assert!(
        worse
            .unexpected_failures
            .iter()
            .any(|f| f.contains("kl_max")),
        "{:?}",
        worse.unexpected_failures
    );
    // Row 1 at 6.5e-3 passes on its floor, so only row 0 fails, at 6.0e-3: within the ceiling.
    let within = report(6.5e-3);
    assert_eq!(
        within.matched_known.len(),
        1,
        "{:?}",
        within.unexpected_failures
    );
}

#[test]
fn known_numeric_defect_matches_within_ceiling_and_fails_worse_regression() {
    let table = [
        KnownDefect {
            id: "test-decode-kl",
            backlog: "shadow-gate-findings",
            model: "Qwen3-0.6B-Q4_K_M.gguf",
            config: "gpu-kv-q8-float",
            scope: DeviceScope::CoopmatOnly,
            route: DefectRoute::Other,
            matcher: DefectMatch::Numeric {
                prompts: &[0],
                phase: "decode",
                metric: "kl_max",
                max_measured: 7.0e-3,
            },
            note: "bounded kl_max",
        },
        KnownDefect {
            id: "test-prefill-top1",
            backlog: "shadow-gate-findings",
            model: "gemma-3-1b-it-Q4_K_M.gguf",
            config: "gpu",
            scope: DeviceScope::NoCoopmatOnly,
            route: DefectRoute::Other,
            matcher: DefectMatch::Numeric {
                prompts: &[2],
                phase: "prefill",
                metric: "top1",
                max_measured: 1.80,
            },
            note: "bounded top1 widest_miss",
        },
    ];

    // 1. kl_max within ceiling (6.0e-3 <= 7.0e-3, over F32 bound 5.0e-5) -> matched.
    let f32_report = PrecisionReport::from_tags(
        &[
            linear_tag(Phase::Prefill, 0, Act::F32, "native_gemm_fma"),
            linear_tag(Phase::Decode, 0, Act::F32, "native_q4k"),
        ],
        &[],
        &[],
    );
    let off = make_scored(0.25, 0.25, 0.25, 0.0, 0.0, 0.0, None);
    // Set decode kl_max = 6.0e-3, keep kl_mean tiny by putting kl only at row 0? Instead set
    // offset kl_mean high enough that only kl_max fails!
    let mut gpu_in = make_scored(0.25, 0.25, 0.25, 1e-6, 1e-6, 0.0, None);
    gpu_in.decode = RunScore::new(0.25);
    gpu_in.decode.add(
        0,
        &RowScore {
            kl: 6.0e-3,
            topk_cos: 1.0,
            logit_dev: 0.0,
            top1_agrees: true,
            margin: 1.0,
            ref_top1_rank: 0,
        },
    );
    for i in 1..20 {
        gpu_in.decode.add(
            i,
            &RowScore {
                kl: 0.0,
                topk_cos: 1.0,
                logit_dev: 0.0,
                top1_agrees: true,
                margin: 1.0,
                ref_top1_rank: 0,
            },
        );
    }
    // Offset kl_mean = 2e-4 -> kl_mean bound = 5e-4 > measured 3e-4, while kl_max bound =
    // 5e-4 < measured 6.0e-3!
    let mut off_kv = off.clone();
    off_kv.decode = make_run_score(20, 2.0e-4, 0.25, None);
    let v_in = evaluate_prompt(&f32_report, &gpu_in, &off_kv, None, None);
    let rep_in = evaluate_run(
        &table,
        "Qwen3-0.6B-Q4_K_M.gguf",
        "gpu-kv-q8-float",
        &RunEnv::coopmat(),
        &[(0, v_in)],
        &[],
    );
    assert_eq!(rep_in.matched_known.len(), 1);
    assert!(
        rep_in.unexpected_failures.is_empty(),
        "{:?}",
        rep_in.unexpected_failures
    );
    assert!(rep_in.stale_defects.is_empty());

    // Worse kl_max regression (9.0e-3 > 7.0e-3) MUST fail loudly!
    let mut gpu_worse = gpu_in.clone();
    gpu_worse.decode = RunScore::new(0.25);
    gpu_worse.decode.add(
        0,
        &RowScore {
            kl: 9.0e-3,
            topk_cos: 1.0,
            logit_dev: 0.0,
            top1_agrees: true,
            margin: 1.0,
            ref_top1_rank: 0,
        },
    );
    for i in 1..20 {
        gpu_worse.decode.add(
            i,
            &RowScore {
                kl: 0.0,
                topk_cos: 1.0,
                logit_dev: 0.0,
                top1_agrees: true,
                margin: 1.0,
                ref_top1_rank: 0,
            },
        );
    }
    let v_worse = evaluate_prompt(&f32_report, &gpu_worse, &off_kv, None, None);
    let rep_worse = evaluate_run(
        &table,
        "Qwen3-0.6B-Q4_K_M.gguf",
        "gpu-kv-q8-float",
        &RunEnv::coopmat(),
        &[(0, v_worse)],
        &[],
    );
    assert!(rep_worse.matched_known.is_empty());
    assert!(
        rep_worse
            .unexpected_failures
            .iter()
            .any(|f| f.contains("kl_max")),
        "{:?}",
        rep_worse.unexpected_failures
    );

    // 2. top1 widest_miss within ceiling (1.682 <= 1.80) -> matched; worse (2.10 > 1.80) ->
    //    unexpected failure.
    let int8_act = Act::Int8 {
        quant: Q8_PLAIN,
        fused: false,
    };
    let int8_report = PrecisionReport::from_tags(
        &[
            linear_tag(Phase::Prefill, 0, int8_act, "native_gemm_mmq_q4k"),
            linear_tag(Phase::Decode, 0, int8_act, "native_mmv_mrow_q4k"),
        ],
        &[],
        &[],
    );
    let off_i8 = make_scored(1.50, 1.50, 1.50, 1e-3, 1e-3, 1e-3, None);
    let gpu_t1_ok = make_scored(1.50, 1.50, 1.50, 1e-3, 1e-3, 1e-3, Some(1.682));
    let v_t1_ok = evaluate_prompt(&int8_report, &gpu_t1_ok, &off_i8, None, None);
    let rep_t1_ok = evaluate_run(
        &table,
        "gemma-3-1b-it-Q4_K_M.gguf",
        "gpu",
        &RunEnv::no_coopmat(),
        &[(2, v_t1_ok)],
        &[],
    );
    assert_eq!(rep_t1_ok.matched_known.len(), 1);
    assert!(rep_t1_ok.unexpected_failures.is_empty());
    assert!(rep_t1_ok.stale_defects.is_empty());

    let gpu_t1_worse = make_scored(1.50, 1.50, 1.50, 1e-3, 1e-3, 1e-3, Some(2.10));
    let v_t1_worse = evaluate_prompt(&int8_report, &gpu_t1_worse, &off_i8, None, None);
    let rep_t1_worse = evaluate_run(
        &table,
        "gemma-3-1b-it-Q4_K_M.gguf",
        "gpu",
        &RunEnv::no_coopmat(),
        &[(2, v_t1_worse)],
        &[],
    );
    assert!(rep_t1_worse.matched_known.is_empty());
    assert!(
        rep_t1_worse
            .unexpected_failures
            .iter()
            .any(|f| f.contains("top-1")),
        "{:?}",
        rep_t1_worse.unexpected_failures
    );

    // 3. Non-finite measured values (`NaN` and `INFINITY`) must NEVER match a Numeric ceiling.
    for bad_val in [f64::NAN, f64::INFINITY] {
        let bad_verdict = ShadowVerdict::Fail {
            phases: Vec::new(),
            routing: None,
            reasons: vec![format!("decode [KV8]: kl_max {bad_val} over bound")],
            structured_failures: vec![ShadowFailure::Numeric {
                phase: "decode",
                metric: "kl_max",
                measured: bad_val,
                message: format!("decode [KV8]: kl_max {bad_val} over bound"),
            }],
        };
        let rep_bad = evaluate_run(
            &table,
            "Qwen3-0.6B-Q4_K_M.gguf",
            "gpu-kv-q8-float",
            &RunEnv::coopmat(),
            &[(0, bad_verdict)],
            &[],
        );
        assert!(
            rep_bad.matched_known.is_empty(),
            "non-finite {bad_val} must never match a numeric known defect"
        );
        assert_eq!(rep_bad.unexpected_failures.len(), 1);
        assert_eq!(rep_bad.stale_defects.len(), 1);
    }
}

#[test]
fn known_not_emulated_defect_matches_reason_and_rejects_other_refusals() {
    let table = [KnownDefect {
        id: "test-conflict",
        backlog: "emulation-attention-gaps",
        model: "synthetic-f16",
        config: "gpu-ub32",
        scope: DeviceScope::CoopmatOnly,
        route: DefectRoute::Other,
        matcher: DefectMatch::NotEmulated {
            reason_contains: "conflicted op",
        },
        note: "ub32 conflict",
    }];

    let ok = evaluate_run(
        &table,
        "synthetic-f16",
        "gpu-ub32",
        &RunEnv::coopmat(),
        &[(
            1,
            ShadowVerdict::NotEmulated("the report is refused: 13 conflicted ops".into()),
        )],
        &[],
    );
    assert_eq!(ok.matched_known.len(), 1);
    assert!(
        ok.matched_known[0]
            .summary()
            .contains("known, emulation-attention-gaps")
    );
    assert!(ok.unexpected_failures.is_empty());
    assert!(ok.stale_defects.is_empty());

    // Different refusal reason must NOT match!
    let other = evaluate_run(
        &table,
        "synthetic-f16",
        "gpu-ub32",
        &RunEnv::coopmat(),
        &[(
            1,
            ShadowVerdict::NotEmulated("the report is refused: 1 untagged dispatch".into()),
        )],
        &[],
    );
    assert!(other.matched_known.is_empty());
    assert_eq!(other.unexpected_not_emulated.len(), 1);
    assert_eq!(other.unexpected_failures.len(), 1);
    assert_eq!(other.stale_defects.len(), 1);
}

#[test]
fn fixed_run_triggers_stale_known_defect_failure() {
    let table = [KnownDefect {
        id: "test-fixed-mix",
        backlog: "mixed-precision-phases",
        model: "Bonsai-1.7B-Q1_0.gguf",
        config: "gpu",
        scope: DeviceScope::CoopmatOnly,
        route: DefectRoute::Other,
        matcher: DefectMatch::MixedPhase {
            phase: "prefill",
            linear_math: &["F32", "F16-operand"],
        },
        note: "previously mixed",
    }];

    let clean_report = PrecisionReport::from_tags(
        &[
            linear_tag(Phase::Prefill, 0, Act::F16, "native_gemm_q1_0"),
            linear_tag(Phase::Decode, 0, Act::F32, "native_q1_0"),
        ],
        &[],
        &[],
    );
    let scores = make_scored(0.25, 0.25, 0.25, 1e-6, 1e-6, 1e-6, None);
    let pass = evaluate_prompt(&clean_report, &scores, &scores, None, None);
    assert!(pass.is_pass());

    let rep = evaluate_run(
        &table,
        "Bonsai-1.7B-Q1_0.gguf",
        "gpu",
        &RunEnv::coopmat(),
        &[(0, pass)],
        &[],
    );
    assert!(rep.matched_known.is_empty());
    assert!(rep.unexpected_failures.is_empty());
    assert_eq!(rep.stale_defects.len(), 1);
    assert_eq!(rep.stale_defects[0].id, "test-fixed-mix");
    assert!(
        rep.stale_defects[0]
            .summary()
            .contains("mixed-precision-phases")
    );
}

#[test]
fn device_scoped_defect_is_not_stale_on_other_device_class() {
    let table = [
        KnownDefect {
            id: "coopmat-only-defect",
            backlog: "shadow-gate-findings",
            model: "Bonsai-1.7B-Q1_0.gguf",
            config: "gpu",
            scope: DeviceScope::CoopmatOnly,
            route: DefectRoute::Other,
            matcher: DefectMatch::MixedPhase {
                phase: "prefill",
                linear_math: &["F32", "F16-operand"],
            },
            note: "coopmat only",
        },
        KnownDefect {
            id: "nocoopmat-only-defect",
            backlog: "shadow-gate-findings",
            model: "Bonsai-1.7B-Q1_0.gguf",
            config: "gpu",
            scope: DeviceScope::NoCoopmatOnly,
            route: DefectRoute::Other,
            matcher: DefectMatch::Numeric {
                prompts: &[0],
                phase: "prefill",
                metric: "kl_max",
                max_measured: 1e-2,
            },
            note: "no-coopmat only",
        },
    ];

    let clean_report = PrecisionReport::from_tags(
        &[
            linear_tag(Phase::Prefill, 0, Act::F32, "native_q1_0"),
            linear_tag(Phase::Decode, 0, Act::F32, "native_q1_0"),
        ],
        &[],
        &[],
    );
    let scores = make_scored(0.25, 0.25, 0.25, 1e-6, 1e-6, 1e-6, None);
    let pass = evaluate_prompt(&clean_report, &scores, &scores, None, None);

    // On NoCoopmat: CoopmatOnly is NOT stale, only NoCoopmatOnly is stale.
    let rep_nc = evaluate_run(
        &table,
        "Bonsai-1.7B-Q1_0.gguf",
        "gpu",
        &RunEnv::no_coopmat(),
        &[(0, pass.clone())],
        &[],
    );
    assert_eq!(rep_nc.stale_defects.len(), 1);
    assert_eq!(rep_nc.stale_defects[0].id, "nocoopmat-only-defect");

    // On Coopmat: NoCoopmatOnly is NOT stale, only CoopmatOnly is stale.
    let rep_cm = evaluate_run(
        &table,
        "Bonsai-1.7B-Q1_0.gguf",
        "gpu",
        &RunEnv::coopmat(),
        &[(0, pass)],
        &[],
    );
    assert_eq!(rep_cm.stale_defects.len(), 1);
    assert_eq!(rep_cm.stale_defects[0].id, "coopmat-only-defect");

    // Targeted RADV entries are NOT stale on Intel Xe1, NVIDIA MX550, AMD Windows, or RDNA4.
    let xe1 = office_xe1_env();
    let win_rdna3 = RunEnv {
        has_f16_coopmat: true,
        float_coopmat: true,
        quant_coopmat: true,
        coopmat_fresh_acc: false,
        has_i8_dot: true,
        arch: Some("AmdRdna3"),
        driver: Some("AMD_PROPRIETARY".into()),
        integrated: None,
        device_id: None,
        int8: Vec::new(),
        kernel_settings_changed: false,
    };
    let rdna4 = RunEnv {
        has_f16_coopmat: true,
        float_coopmat: false,
        quant_coopmat: true,
        coopmat_fresh_acc: false,
        has_i8_dot: true,
        arch: Some("AmdRdna4"),
        driver: Some("MESA_RADV".into()),
        integrated: None,
        device_id: None,
        int8: Vec::new(),
        kernel_settings_changed: false,
    };
    let pass_clean = evaluate_prompt(&clean_report, &scores, &scores, None, None);
    let rep_xe1 = evaluate_default_run(
        "gemma-3-1b-it-Q4_K_M.gguf",
        "gpu",
        &xe1,
        &[(0, pass_clean.clone())],
        &[],
    );
    // The Xe1 run passes, so exactly the entries scoped to it are applicable and stale; a
    // RADV-scoped entry leaking in, or a `gpu`-config Xe1 entry going missing, both change
    // this list.
    let mut stale_xe1: Vec<&str> = rep_xe1.stale_defects.iter().map(|s| s.id).collect();
    stale_xe1.sort_unstable();
    assert_eq!(
        stale_xe1,
        ["gemma3-1b-gpu-int8-decode-mixed-xe1"],
        "staleness on Intel Xe1 ANV must cover exactly its own entries, never the \
         RADV-scoped ones: {:?}",
        rep_xe1.stale_defects
    );
    let rep_win_rdna3 = evaluate_default_run(
        "Qwen3-1.7B-Q4_K_M.gguf",
        "gpu",
        &win_rdna3,
        &[(0, pass_clean.clone())],
        &[],
    );
    assert!(
        rep_win_rdna3.stale_defects.is_empty(),
        "RADV-scoped Qwen3-1.7B Int8 entries must not be stale on AMD_PROPRIETARY RDNA3: {:?}",
        rep_win_rdna3.stale_defects
    );
    // The RDNA2 top-1 entry is stale on its own device, and only there.
    let raphael = RunEnv {
        has_f16_coopmat: false,
        float_coopmat: true,
        quant_coopmat: true,
        coopmat_fresh_acc: false,
        has_i8_dot: true,
        arch: Some("AmdRdna2"),
        driver: Some("MESA_RADV".into()),
        integrated: Some(true),
        device_id: None,
        int8: Vec::new(),
        kernel_settings_changed: false,
    };
    let rdna2_entry = "gemma3-1b-gpu-int8-prefill-top1-rdna2";
    let stale_on = |env: &RunEnv| {
        stale_after_a_clean_run("gemma-3-1b-it-Q4_K_M.gguf", "gpu", env).contains(&rdna2_entry)
    };
    assert!(stale_on(&raphael), "{rdna2_entry} on its own device");
    assert!(
        !stale_on(&rdna4),
        "{rdna2_entry} must not be stale on RDNA4"
    );

    // Metal (`precision: None` -> `check_known_defects = false`) skips Vulkan defect staleness.
    let metal = ShadowRunOutcome::finalize_for(
        "exl3-qwen3-0.6b-3.0bpw",
        "gpu",
        None,
        vec![(
            0,
            ShadowVerdict::NotEmulated("the run reported no precision".into()),
        )],
        true,
        false,
    );
    assert!(
        metal.known_defects.stale_defects.is_empty(),
        "Metal precision: None must skip Vulkan defect staleness: {:?}",
        metal.known_defects.stale_defects
    );
    assert!(
        metal.known_defects.unexpected_failures.is_empty(),
        "{:?}",
        metal.known_defects.unexpected_failures
    );
}

/// The office machine's Intel Xe1 (Mesa ANV) device, as the known-defect scopes key it.
fn office_xe1_env() -> RunEnv {
    RunEnv {
        has_f16_coopmat: false,
        float_coopmat: true,
        quant_coopmat: true,
        coopmat_fresh_acc: false,
        has_i8_dot: true,
        arch: Some("IntelXe1"),
        driver: Some("INTEL_OPEN_SOURCE_MESA".into()),
        integrated: Some(true),
        device_id: Some(0xa721),
        int8: Vec::new(),
        kernel_settings_changed: false,
    }
}

/// The office machine's NVIDIA MX550 (proprietary driver) device.
fn office_mx550_env() -> RunEnv {
    RunEnv {
        has_f16_coopmat: false,
        float_coopmat: true,
        quant_coopmat: true,
        coopmat_fresh_acc: false,
        has_i8_dot: true,
        arch: Some("NvidiaPreTuring"),
        driver: Some("NVIDIA_PROPRIETARY".into()),
        integrated: Some(false),
        device_id: Some(0x1f9f),
        int8: Vec::new(),
        kernel_settings_changed: false,
    }
}

/// The cells the office machine's two GPUs actually reported (docs/testing/gpu-tolerance/shadow-sweeps.md,
/// "Shadow sweeps by device", office-infr, 2026-12-12), replayed through the real table.
/// Every cell must match its entry: a ceiling below the measurement, a mistyped scope string
/// or a missing entry fails here, where the table-with-shadow gate mode would only log an
/// `UNEXPECTED:` line.
/// The MX550 prompt 2 `first` `kl_max` cell was dropped after the Int8 floor re-judge
/// (`docs/testing/gpu-tolerance/precision-and-op-tap.md`, "The per-row `kl_max` floor"): the floor passes it.
/// The Xe1 prompt 1 decode `kl_max` cell was dropped too (`docs/testing/gpu-tolerance/shadow-sweeps.md`,
/// "The per-row `kl_max` floor"): it no longer fails.
/// The Xe1 prompt 1 decode `kl_mean` cells and the MX550's prompt 0 decode `kl_max` and
/// `gpu-ub32` prefill top-1 cells have no entry either: they do not fire on `dbc3dd9a1` (same doc).
#[test]
fn the_office_machine_cells_are_all_accounted_for() {
    let model = "gemma-3-1b-it-Q4_K_M.gguf";
    let xe1 = office_xe1_env();
    let mx550 = office_mx550_env();

    fn mixed_decode() -> ShadowFailure {
        mixed_failure("decode", F32_INT8)
    }
    fn accounted(model: &str, config: &str, env: &RunEnv, prompts: &[(usize, Vec<ShadowFailure>)]) {
        let verdicts: Vec<(usize, ShadowVerdict)> = prompts
            .iter()
            .map(|(pi, structured_failures)| {
                (
                    *pi,
                    ShadowVerdict::Fail {
                        phases: Vec::new(),
                        routing: None,
                        reasons: Vec::new(),
                        structured_failures: structured_failures.clone(),
                    },
                )
            })
            .collect();
        accounted_verdicts(model, config, env, &verdicts);
    }

    for config in ["gpu", "gpu-ub32"] {
        accounted(
            model,
            config,
            &xe1,
            &[
                (0, vec![mixed_decode()]),
                (1, vec![mixed_decode()]),
                (2, vec![mixed_decode()]),
            ],
        );
        // The `gpu-ub32` prefill top-1 miss no longer fails, so it has no entry.
        let mut prompt2 = vec![
            numeric("first", "kl_mean", 6.2322e-1),
            numeric("first", "top1", 1.586),
            mixed_decode(),
        ];
        if config == "gpu" {
            prompt2.push(numeric("prefill", "top1", 1.682));
        }
        accounted(
            model,
            config,
            &mx550,
            &[
                (0, vec![mixed_decode()]),
                (1, vec![mixed_decode()]),
                (2, prompt2),
            ],
        );
    }
}

const B32: Math = Math::Int8(Int8Act::Block32);
const TWO_CODE: Math = Math::Int8(Int8Act::Block32TwoCode);
/// The math set Intel Xe1 reports for the `gpu-ub32` prompt 1 prefill of Qwen3.5 and ERNIE.
const XE1_TAIL_WIDE: &[Math] = &[Math::F32, B32, TWO_CODE];

/// A failed shadow verdict carrying `failures`.
fn failing(failures: Vec<ShadowFailure>) -> ShadowVerdict {
    ShadowVerdict::Fail {
        phases: Vec::new(),
        routing: None,
        reasons: Vec::new(),
        structured_failures: failures,
    }
}

/// The Qwen3.5-0.8B `gemv.kq_warp` mixed decode on the office machine's two GPUs, replayed
/// through the real table: every `gpu` cell matches its entry and no applicable entry goes
/// stale. The `gpu-ub32` cells are replayed by
/// `the_ub32_tail_mixed_prefill_is_accounted_for_on_the_office_machine`.
#[test]
fn the_qwen35_kq_warp_mixed_decode_is_accounted_for_on_the_office_machine() {
    let mixed = || failing(vec![mixed_failure("decode", F32_INT8)]);
    for env in [office_xe1_env(), office_mx550_env()] {
        accounted_verdicts(
            "Qwen3.5-0.8B-Q4_K_M.gguf",
            "gpu",
            &env,
            &[(0, mixed()), (1, mixed()), (2, mixed())],
        );
    }
}

/// The `gpu-ub32` prompt 1 prefill mix on the office machine's two GPUs: the tail chunk's F32
/// Linears beside the int8 kernels of the 32-row chunk. Each device's exact observed set
/// matches its own entry. Without the prefill failure (the tail on the int8 route) that entry,
/// and only it, goes stale; the other device's set and a foreign driver leave the prefill
/// failure unexpected. Qwen3.5 also replays its decode mix on all three prompts.
#[test]
fn the_ub32_tail_mixed_prefill_is_accounted_for_on_the_office_machine() {
    let xe1_q3: &[Math] = &[Math::F32, TWO_CODE];
    let mx550: &[Math] = F32_INT8;
    // (model, entry id prefix, Xe1 set, MX550 set)
    let cells: [(&str, &str, &[Math], &[Math]); 4] = [
        ("Qwen3-0.6B-Q4_K_M.gguf", "qwen3-0.6b", xe1_q3, mx550),
        ("Qwen3-1.7B-Q4_K_M.gguf", "qwen3-1.7b", xe1_q3, mx550),
        (
            "Qwen3.5-0.8B-Q4_K_M.gguf",
            "qwen35-0.8b",
            XE1_TAIL_WIDE,
            mx550,
        ),
        (
            "ERNIE-4.5-0.3B-PT-Q4_K_M.gguf",
            "ernie-0.3b-q4",
            XE1_TAIL_WIDE,
            mx550,
        ),
    ];
    // Prompt 1 as observed: the prefill mix of `prefill_math` (when the tail still mixes) and,
    // for Qwen3.5, its decode mix too. Qwen3.5's decode entry also applies on prompts 0 and 2,
    // so those are replayed or it reports stale.
    let run = |model: &str, env: &RunEnv, prefill_math: Option<&[Math]>| {
        let decode = || mixed_failure("decode", F32_INT8);
        let mut prompt1: Vec<ShadowFailure> = prefill_math
            .map(|math| mixed_failure("prefill", math))
            .into_iter()
            .collect();
        let mut verdicts = Vec::new();
        if model.starts_with("Qwen3.5") {
            prompt1.push(decode());
            verdicts.push((0, failing(vec![decode()])));
            verdicts.push((2, failing(vec![decode()])));
        }
        // A prompt whose phases all pass is a `Pass`, as a live run reports it.
        verdicts.push((
            1,
            if prompt1.is_empty() {
                ShadowVerdict::Pass {
                    phases: Vec::new(),
                    routing: None,
                }
            } else {
                failing(prompt1)
            },
        ));
        evaluate_default_run(model, "gpu-ub32", env, &verdicts, &[])
    };
    let prefill_unexpected = |report: &KnownDefectReport| {
        report
            .unexpected_failures
            .iter()
            .any(|f| f.contains("prompt 1 shadow: prefill"))
    };
    for (model, prefix, xe1_math, mx550_math) in cells {
        for (env, dev, math, other) in [
            (office_xe1_env(), "xe1", xe1_math, mx550_math),
            (office_mx550_env(), "mx550", mx550_math, xe1_math),
        ] {
            let ok = run(model, &env, Some(math));
            assert!(ok.unexpected_failures.is_empty(), "{model} {dev}");
            assert!(ok.stale_defects.is_empty(), "{model} {dev}");
            // The tail on the int8 route: no prefill failure, so the device's own prefill
            // entry is the one left stale.
            let int8_tail = run(model, &env, None);
            assert!(int8_tail.unexpected_failures.is_empty(), "{model} {dev}");
            let stale: Vec<&str> = int8_tail.stale_defects.iter().map(|d| d.id).collect();
            assert_eq!(
                stale,
                [format!("{prefix}-gpu-ub32-int8-prefill-mixed-{dev}")],
                "{model} {dev}"
            );
            // The other device's set is not this device's observed one.
            assert!(
                prefill_unexpected(&run(model, &env, Some(other))),
                "{model} {dev}"
            );
            // A foreign driver is out of scope.
            let foreign = RunEnv {
                driver: Some("MESA_RADV".into()),
                ..env
            };
            assert!(
                prefill_unexpected(&run(model, &foreign, Some(math))),
                "{model} {dev}"
            );
        }
    }
}

/// The office-infr entries are keyed to their own hardware. Widening one scope — to `Any`,
/// or by dropping `coopmat`/`arch`/`driver` — would excuse the same mixing on a device whose
/// cells the replay test does not replay, where the live gate only logs an unexpected line.
/// Every new entry must apply to its own device and to none of the foreign ones.
#[test]
fn the_office_machine_entries_stay_scoped_to_their_devices() {
    let xe1 = office_xe1_env();
    let mx550 = office_mx550_env();
    // The same vendors' other parts, and the RADV/Windows devices whose own cells other
    // entries cover.
    let foreign = [
        (
            "RDNA3 XTX RADV",
            RunEnv {
                has_f16_coopmat: true,
                float_coopmat: true,
                quant_coopmat: true,
                coopmat_fresh_acc: false,
                has_i8_dot: true,
                arch: Some("AmdRdna3"),
                driver: Some("MESA_RADV".into()),
                integrated: None,
                device_id: None,
                int8: Vec::new(),
                kernel_settings_changed: false,
            },
        ),
        (
            "RDNA2 Raphael RADV",
            RunEnv {
                has_f16_coopmat: false,
                float_coopmat: true,
                quant_coopmat: true,
                coopmat_fresh_acc: false,
                has_i8_dot: true,
                arch: Some("AmdRdna2"),
                driver: Some("MESA_RADV".into()),
                integrated: None,
                device_id: None,
                int8: Vec::new(),
                kernel_settings_changed: false,
            },
        ),
        (
            "RDNA3 AMD Windows",
            RunEnv {
                has_f16_coopmat: true,
                float_coopmat: true,
                quant_coopmat: true,
                coopmat_fresh_acc: false,
                has_i8_dot: true,
                arch: Some("AmdRdna3"),
                driver: Some("AMD_PROPRIETARY".into()),
                integrated: None,
                device_id: None,
                int8: Vec::new(),
                kernel_settings_changed: false,
            },
        ),
        (
            "RDNA4 RADV",
            RunEnv {
                has_f16_coopmat: true,
                float_coopmat: false,
                quant_coopmat: true,
                coopmat_fresh_acc: false,
                has_i8_dot: true,
                arch: Some("AmdRdna4"),
                driver: Some("MESA_RADV".into()),
                integrated: None,
                device_id: None,
                int8: Vec::new(),
                kernel_settings_changed: false,
            },
        ),
        (
            "Xe2 ANV",
            RunEnv {
                has_f16_coopmat: false,
                float_coopmat: true,
                quant_coopmat: true,
                coopmat_fresh_acc: false,
                has_i8_dot: true,
                arch: Some("IntelXe2"),
                driver: Some("INTEL_OPEN_SOURCE_MESA".into()),
                integrated: None,
                device_id: None,
                int8: Vec::new(),
                kernel_settings_changed: false,
            },
        ),
        (
            "Xe1 Windows proprietary",
            RunEnv {
                has_f16_coopmat: false,
                float_coopmat: true,
                quant_coopmat: true,
                coopmat_fresh_acc: false,
                has_i8_dot: true,
                arch: Some("IntelXe1"),
                driver: Some("INTEL_PROPRIETARY_WINDOWS".into()),
                integrated: None,
                device_id: None,
                int8: Vec::new(),
                kernel_settings_changed: false,
            },
        ),
        (
            "Ampere proprietary",
            RunEnv {
                has_f16_coopmat: true,
                float_coopmat: true,
                quant_coopmat: true,
                coopmat_fresh_acc: false,
                has_i8_dot: true,
                arch: Some("NvidiaAmpere"),
                driver: Some("NVIDIA_PROPRIETARY".into()),
                integrated: None,
                device_id: None,
                int8: Vec::new(),
                kernel_settings_changed: false,
            },
        ),
    ];
    let mut checked = 0;
    for defect in KNOWN_DEFECTS {
        let DeviceScope::Targeted {
            coopmat,
            i8_dot,
            arch,
            driver,
            ..
        } = defect.scope
        else {
            continue;
        };
        let Some(arch) = arch else { continue };
        if !matches!(arch, "IntelXe1" | "NvidiaPreTuring") {
            continue;
        }
        checked += 1;
        // The arch+driver pair is what keys these entries to a device: a dropped field
        // silently widens the entry to a whole vendor, which no live run here would show.
        assert_eq!(
            coopmat,
            Some(false),
            "{} must keep its coopmat class",
            defect.id
        );
        assert!(i8_dot.is_some(), "{} must keep its i8_dot class", defect.id);
        assert!(driver.is_some(), "{} must keep its driver", defect.id);
        let own = if arch == "IntelXe1" { &xe1 } else { &mx550 };
        assert!(
            defect.scope.matches(own),
            "{} must apply to its own device",
            defect.id
        );
        for (label, env) in &foreign {
            assert!(
                !defect.scope.matches(env),
                "{} must not apply on {label}: {:?}",
                defect.id,
                defect.scope
            );
        }
    }
    assert_eq!(checked, 21, "every office-infr entry must be checked");
}

/// Replays `verdicts` of one `(model, config)` run through the real table and asserts every
/// observed cell matched an entry and no applicable entry went stale; returns the report.
pub(super) fn accounted_verdicts(
    model: &str,
    config: &str,
    env: &RunEnv,
    verdicts: &[(usize, ShadowVerdict)],
) -> KnownDefectReport {
    let report = evaluate_default_run(model, config, env, verdicts, &[]);
    assert!(
        report.unexpected_failures.is_empty(),
        "{model} {config} on {env:?}: an observed cell matched no entry: {:?}",
        report.unexpected_failures
    );
    assert!(
        report.stale_defects.is_empty(),
        "{model} {config} on {env:?}: an applicable entry never matched: {:?}",
        report.stale_defects
    );
    report
}

pub(super) fn numeric(phase: &'static str, metric: &'static str, measured: f64) -> ShadowFailure {
    ShadowFailure::Numeric {
        phase,
        metric,
        measured,
        message: format!("{phase} {metric} {measured:e}"),
    }
}

pub(super) fn mixed_failure(phase: &'static str, linear_math: &[Math]) -> ShadowFailure {
    ShadowFailure::MixedPhase {
        phase,
        linear_math: linear_math.to_vec(),
        message: format!("{phase} mixes {linear_math:?}"),
    }
}

pub(super) const F32_INT8: &[Math] = &[Math::F32, Math::Int8(Int8Act::Block32)];
pub(super) const F32_F16: &[Math] = &[Math::F32, Math::F16Operand];
pub(super) const F16_INT8: &[Math] = &[Math::F16Operand, Math::Int8(Int8Act::Block32)];
pub(super) const F32_F16_INT8: &[Math] =
    &[Math::F32, Math::F16Operand, Math::Int8(Int8Act::Block32)];

/// The environment a live run of gate configuration `config` reports on a device with
/// `device`'s capabilities: the configuration's own edit applied to a default engine
/// configuration, read back through the switches the backend folds into the run's flags,
/// never guessed from the name. `has_f16_coopmat` needs `kernels.vulkan.f16`,
/// `kernels.vulkan.coopmat` and not `kernels.vulkan.force_wave64` (the backend's
/// `f16_coopmat_usable`); `has_i8_dot` needs `kernels.vulkan.i8_dot`. Each of
/// `float_coopmat`, `quant_coopmat` and `coopmat_fresh_acc` is the device's resolved tuning
/// value unless the configuration pins that key, read with the resolver's own boolean parser.
/// The `gemm.cm8` and `gemm.float_cm8` tuning pins, which pick the coopmat tile shape, are not
/// mirrored: no gate configuration sets them. A device that is natively wave64 is already in
/// `device`'s flags.
pub(super) fn run_env_for(config: &str, device: &RunEnv) -> RunEnv {
    let mut engine = EngineConfig::default();
    (gpu_config(config).expect("a GPU_CONFIGS name").edit)(&mut engine);
    let vulkan = &engine.kernels.vulkan;
    let pinned_or = |key, resolved| {
        vulkan.tune.value_for(key).map_or(resolved, |v| {
            #[cfg(vulkan_backend)]
            {
                infr_vulkan::tuning::parse_bool(v).expect("a boolean pin")
            }
            #[cfg(not(vulkan_backend))]
            {
                match v {
                    "1" | "true" | "yes" | "on" => true,
                    "0" | "false" | "no" | "off" => false,
                    other => panic!("expected true or false (got {other:?})"),
                }
            }
        })
    };
    RunEnv {
        has_f16_coopmat: device.has_f16_coopmat
            && vulkan.f16
            && vulkan.coopmat
            && !vulkan.force_wave64,
        // A pinned tuning key wins over the device's tuning row, as in the backend; otherwise
        // the device's resolved value (`float_coopmat` is false on RDNA4 RADV).
        float_coopmat: pinned_or("gemm.float_coopmat", device.float_coopmat),
        quant_coopmat: pinned_or("gemm.quant_coopmat", device.quant_coopmat),
        coopmat_fresh_acc: pinned_or("gemm.coopmat_fresh_acc", device.coopmat_fresh_acc),
        has_i8_dot: device.has_i8_dot && vulkan.i8_dot,
        ..device.clone()
    }
}

/// Every non-PASS cell the RX 9060 XT (RDNA4, RADV, Mesa 26.3.1) reported in the shadow sweep of
/// 2026-12-12 (docs/testing/gpu-tolerance/shadow-sweeps.md, "Shadow sweeps by device", "linux-9060xt"), replayed
/// through the real table, the cells existing entries cover included. Each `(model, config)` is one
/// run: every cell must match an entry and every entry applicable to it must match a cell. Every
/// entry that applies to the card must also have been hit, except those of a model the run skipped,
/// or the replay is missing a run. The three Bonsai-2 2B GGUFs were not cached for that sweep;
/// their cells come from the later run at `fa312854` (the same "linux-9060xt" subsection) and are
/// replayed with the rest. The `ub32` prompt 1 "conflicted op" refusals that the sweep and that run
/// reported are not among the replayed cells: the per-forward emulation removed them, and each must
/// match no entry.
///
/// Some `lfm3-q4` cells depart from the sweep and follow the runs under the shipped tuning: `gpu`
/// prompt 0 prefill mixes F16-operand and Int8/b32, `gpu-ub32` prompt 1 prefill mixes F32,
/// F16-operand and Int8/b32, and `gpu-ub32` prompt 0 replays its decode only, since no entry
/// matches its prefill.
///
/// The `lfm3-f16` and `synthetic-f16` cells are not replayed: on RDNA4 RADV the
/// `radv-rdna4-float-coopmat-off` tuning row runs F16 prefill on the fma GEMM, which is F32 linear
/// math and passes.
///
/// The `lfm3-q4` `gpu-float*` prompt 0 first `kl_mean` cell of that sweep is not replayed here: the
/// `radv-rdna4-coopmat-fresh-acc` row takes it inside its shadow bound, so the run env carries
/// `coopmat_fresh_acc` and the `-nofa` entries do not apply
/// (`the_lfm3_q4_first_kl_mean_cells_follow_the_fresh_acc_setting` replays it with the row off).
#[test]
fn the_rx_9060_xt_cells_are_all_accounted_for() {
    let rdna4 = RunEnv {
        has_f16_coopmat: true,
        float_coopmat: false,
        quant_coopmat: true,
        coopmat_fresh_acc: true,
        has_i8_dot: true,
        arch: Some("AmdRdna4"),
        driver: Some("MESA_RADV".into()),
        integrated: None,
        device_id: None,
        int8: Vec::new(),
        kernel_settings_changed: false,
    };
    let bonsai = "Bonsai-1.7B-Q1_0.gguf";
    let ernie = "ERNIE-4.5-0.3B-PT-Q4_K_M.gguf";
    let gemma3 = "gemma-3-1b-it-Q4_K_M.gguf";
    let lfm3_q4 = "LFM3-1.7B-Q4_K_M.gguf";
    let qwen3_06 = "Qwen3-0.6B-Q4_K_M.gguf";
    let qwen3_17 = "Qwen3-1.7B-Q4_K_M.gguf";
    let qwen35 = "Qwen3.5-0.8B-Q4_K_M.gguf";
    let bonsai2_q2_0 = "Ternary-Bonsai-2-2B-Q2_0.gguf";
    let bonsai2_pq2_0 = "Ternary-Bonsai-2-2B-PQ2_0.gguf";
    let bonsai2_ptq1_0 = "Ternary-Bonsai-2-2B-PTQ1_0.gguf";
    let dec = || vec![mixed_failure("decode", F32_INT8)];
    let pre = |math| vec![mixed_failure("prefill", math)];
    let pre_dec = |math| {
        vec![
            mixed_failure("prefill", math),
            mixed_failure("decode", F32_INT8),
        ]
    };

    type Run = (&'static str, &'static str, Vec<(usize, Vec<ShadowFailure>)>);
    let mut runs: Vec<Run> = vec![
        (ernie, "gpu", vec![(0, dec()), (1, dec()), (2, dec())]),
        (ernie, "gpu-ub32", vec![(0, dec()), (2, dec())]),
        (
            lfm3_q4,
            "gpu",
            vec![
                (0, pre_dec(F16_INT8)),
                (1, pre_dec(F32_F16)),
                (2, pre_dec(F32_F16)),
            ],
        ),
        (
            lfm3_q4,
            "gpu-ub32",
            vec![
                (0, dec()),
                (1, pre_dec(F32_F16_INT8)),
                (2, pre_dec(F32_F16)),
            ],
        ),
        (
            qwen3_17,
            "gpu",
            vec![(0, pre_dec(F16_INT8)), (1, dec()), (2, dec())],
        ),
        (
            qwen3_17,
            "gpu-ub32",
            vec![(0, pre_dec(F16_INT8)), (2, dec())],
        ),
        (qwen3_06, "gpu", vec![(0, dec()), (1, dec()), (2, dec())]),
        (qwen3_06, "gpu-ub32", vec![(0, dec()), (2, dec())]),
        (
            gemma3,
            "gpu",
            vec![(0, pre_dec(F16_INT8)), (1, dec()), (2, dec())],
        ),
        (
            gemma3,
            "gpu-ub32",
            vec![(0, pre_dec(F16_INT8)), (1, dec()), (2, dec())],
        ),
    ];
    for config in ["gpu", "gpu-ub32", "gpu-float-static"] {
        runs.push((
            bonsai,
            config,
            vec![(0, pre(F32_F16)), (1, pre(F32_F16)), (2, pre(F32_F16))],
        ));
    }
    for config in ["gpu-float", "gpu-float-ub32", "gpu-float-static"] {
        runs.push((
            lfm3_q4,
            config,
            vec![(0, pre(F32_F16)), (1, pre(F32_F16)), (2, pre(F32_F16))],
        ));
    }
    // No entry may excuse these refusals: one that comes back is a regression. The
    // `gpu_seam_tolerance` gate only logs an unexpected refusal under its default
    // `GateMode::TableWithShadow`; it does not fail on it.
    let refused = [
        (ernie, "gpu-ub32", 109),
        (lfm3_q4, "gpu-ub32", 119),
        (qwen3_06, "gpu-ub32", 169),
        (qwen3_06, "gpu-float-ub32", 169),
        (qwen3_17, "gpu-ub32", 169),
        (qwen3_17, "gpu-float-ub32", 169),
        (qwen35, "gpu-ub32", 127),
        (qwen35, "gpu-float-ub32", 127),
        (bonsai2_q2_0, "gpu-ub32", 127),
        (bonsai2_q2_0, "gpu-float-ub32", 127),
        (bonsai2_pq2_0, "gpu-ub32", 127),
        (bonsai2_pq2_0, "gpu-float-ub32", 127),
        (bonsai2_ptq1_0, "gpu-ub32", 127),
    ];
    for (model, config, ops) in refused {
        let reason = format!("{ops} conflicted ops in one forward");
        let verdict = ShadowVerdict::NotEmulated(reason.clone());
        let env = run_env_for(config, &rdna4);
        let report = evaluate_default_run(model, config, &env, &[(1, verdict)], &[]);
        assert_eq!(
            report.unexpected_failures,
            [format!("{config} prompt 1 shadow: not emulated ({reason})")],
            "{model} {config}: an entry excuses the refusal"
        );
    }

    let mut hit_ids = BTreeSet::new();
    for (model, config, prompts) in runs {
        let env = &run_env_for(config, &rdna4);
        let verdicts: Vec<(usize, ShadowVerdict)> = prompts
            .into_iter()
            .map(|(pi, structured_failures)| {
                let verdict = ShadowVerdict::Fail {
                    phases: Vec::new(),
                    routing: None,
                    reasons: Vec::new(),
                    structured_failures,
                };
                (pi, verdict)
            })
            .collect();
        let report = evaluate_default_run(model, config, env, &verdicts, &[]);
        assert!(
            report.unexpected_failures.is_empty(),
            "{model} {config}: a cell matched no entry: {:?}",
            report.unexpected_failures
        );
        assert!(
            report.stale_defects.is_empty(),
            "{model} {config}: an applicable entry never matched: {:?}",
            report.stale_defects
        );
        hit_ids.extend(report.matched_known.iter().map(|m| m.id));
    }
    // Every entry that applies to the card must have been reached: a replay that skips a run
    // passes the two checks above vacuously. The EXL3 model is not cached on this machine.
    for defect in KNOWN_DEFECTS {
        if defect.scope.matches(&run_env_for(defect.config, &rdna4))
            && defect.model != "exl3-qwen3-0.6b-3.0bpw"
        {
            assert!(
                hit_ids.contains(defect.id),
                "{} applies to the RX 9060 XT but no replayed cell matched it",
                defect.id
            );
        }
    }
}

/// The `lfm3-q4` `gpu-float*` prompt 0 first `kl_mean` cell (2.8232e-5 over the 2.0e-5 shadow
/// bound) exists only where the plain WMMA accumulate runs:
/// the `radv-rdna4-coopmat-fresh-acc` row takes it inside the bound. A run that overrides the row
/// off (`INFR_TUNE=gemm.coopmat_fresh_acc=false`) reports it, so the `-nofa` entries must match
/// it there, and under the row they must not apply at all, or they would be reported stale.
/// They live in the K-quant coopmat GEMMs, so a run with `gemm.quant_coopmat` off does not apply
/// them either.
#[test]
fn the_lfm3_q4_first_kl_mean_cells_follow_the_fresh_acc_setting() {
    let rdna4 = |coopmat_fresh_acc| RunEnv {
        has_f16_coopmat: true,
        float_coopmat: false,
        quant_coopmat: true,
        coopmat_fresh_acc,
        has_i8_dot: true,
        arch: Some("AmdRdna4"),
        driver: Some("MESA_RADV".into()),
        integrated: None,
        device_id: None,
        int8: Vec::new(),
        kernel_settings_changed: false,
    };
    let model = "LFM3-1.7B-Q4_K_M.gguf";
    let verdict = |failures| ShadowVerdict::Fail {
        phases: Vec::new(),
        routing: None,
        reasons: Vec::new(),
        structured_failures: failures,
    };
    let pre = || verdict(vec![mixed_failure("prefill", F32_F16)]);
    let pre_first = || {
        verdict(vec![
            numeric("first", "kl_mean", 2.8232e-5),
            mixed_failure("prefill", F32_F16),
        ])
    };
    let mut nofa_ids = BTreeSet::new();
    for config in ["gpu-float", "gpu-float-ub32", "gpu-float-static"] {
        let prompts = [(0, pre_first()), (1, pre()), (2, pre())];
        let env = run_env_for(config, &rdna4(false));
        let report = evaluate_default_run(model, config, &env, &prompts, &[]);
        assert!(
            report.unexpected_failures.is_empty(),
            "{config} with fresh_acc off: a cell matched no entry: {:?}",
            report.unexpected_failures
        );
        assert!(
            report.stale_defects.is_empty(),
            "{config} with fresh_acc off: an applicable entry never matched: {:?}",
            report.stale_defects
        );
        let first: Vec<&str> = report
            .matched_known
            .iter()
            .map(|m| m.id)
            .filter(|id| id.ends_with("-first-kl-mean-rdna4-nofa"))
            .collect();
        assert_eq!(
            first.len(),
            1,
            "{config}: the first kl_mean cell is matched"
        );
        nofa_ids.extend(first);

        // Under the row the entry does not apply: the same cell is unexpected, and the entry
        // is not reported stale on the run that fixed it.
        let env = run_env_for(config, &rdna4(true));
        let report = evaluate_default_run(model, config, &env, &prompts, &[]);
        assert_eq!(
            report.unexpected_failures.len(),
            1,
            "{config} with fresh_acc on: only the first kl_mean cell is unexpected: {:?}",
            report.unexpected_failures
        );
        let clean = [(0, pre()), (1, pre()), (2, pre())];
        let report = evaluate_default_run(model, config, &env, &clean, &[]);
        assert!(
            report.unexpected_failures.is_empty() && report.stale_defects.is_empty(),
            "{config} with fresh_acc on: {report:?}"
        );
    }
    assert_eq!(nofa_ids.len(), 3, "one entry per gpu-float configuration");
    // With the K-quant coopmat GEMMs off the defect cannot occur: the entries do not apply, so a
    // clean run is not reported stale.
    let no_quant = RunEnv {
        quant_coopmat: false,
        ..rdna4(false)
    };
    for config in ["gpu-float", "gpu-float-ub32", "gpu-float-static"] {
        let env = run_env_for(config, &no_quant);
        let clean = [(0, pre()), (1, pre()), (2, pre())];
        let report = evaluate_default_run(model, config, &env, &clean, &[]);
        assert!(
            report.unexpected_failures.is_empty() && report.stale_defects.is_empty(),
            "{config} with quant_coopmat off: {report:?}"
        );
    }
    for defect in KNOWN_DEFECTS
        .iter()
        .filter(|d| d.id.ends_with("-first-kl-mean-rdna4-nofa"))
    {
        assert!(
            defect
                .scope
                .matches(&run_env_for(defect.config, &rdna4(false)))
        );
        assert!(
            !defect
                .scope
                .matches(&run_env_for(defect.config, &rdna4(true)))
        );
        assert!(!defect.scope.matches(&run_env_for(defect.config, &no_quant)));
    }
}

/// `synthetic-f16-gpu-ub32-tail-conflict` lives in the float coopmat GEMMs: it applies where
/// those run on coopmat, and not on RDNA4 under RADV or AMD Windows, whose tuning rows turn
/// `gemm.float_coopmat` off so the F16 GEMM is the fma one. The "RDNA4 AMD Windows" case below
/// with `float_coopmat` true is a run with the setting forced on, not the shipped default.
#[test]
fn the_synthetic_f16_tail_conflict_follows_the_float_coopmat_setting() {
    let defect = KNOWN_DEFECTS
        .iter()
        .find(|d| d.id == "synthetic-f16-gpu-ub32-tail-conflict")
        .expect("the entry exists");
    let env = |coopmat, float_coopmat, arch, driver: &str| RunEnv {
        has_f16_coopmat: coopmat,
        float_coopmat,
        quant_coopmat: true,
        coopmat_fresh_acc: false,
        has_i8_dot: true,
        arch: Some(arch),
        driver: Some(driver.into()),
        integrated: None,
        device_id: None,
        int8: Vec::new(),
        kernel_settings_changed: false,
    };
    for (label, env) in [
        ("RDNA3 XTX RADV", env(true, true, "AmdRdna3", "MESA_RADV")),
        (
            "RDNA4 AMD Windows, float coopmat forced on",
            env(true, true, "AmdRdna4", "AMD_PROPRIETARY"),
        ),
    ] {
        assert!(defect.scope.matches(&env), "must apply on {label}");
    }
    for (label, env) in [
        (
            "RDNA4 RADV, float coopmat off",
            env(true, false, "AmdRdna4", "MESA_RADV"),
        ),
        (
            "no coopmat",
            env(false, true, "IntelXe1", "INTEL_OPEN_SOURCE_MESA"),
        ),
    ] {
        assert!(!defect.scope.matches(&env), "must not apply on {label}");
    }
}

/// The RX 9060 XT entries are keyed to RDNA4 RADV. Dropping `arch`, `driver` or `coopmat`
/// from one scope would excuse the same cells on a device whose runs this table does not
/// replay, where the live gate only logs an unexpected line.
#[test]
fn the_rx_9060_xt_entries_stay_scoped_to_rdna4_radv() {
    let env = |coopmat, i8_dot, float_coopmat, arch, driver: &str| RunEnv {
        has_f16_coopmat: coopmat,
        float_coopmat,
        quant_coopmat: true,
        coopmat_fresh_acc: false,
        has_i8_dot: i8_dot,
        arch: Some(arch),
        driver: Some(driver.into()),
        integrated: None,
        device_id: None,
        int8: Vec::new(),
        kernel_settings_changed: false,
    };
    // The shipped RDNA4 RADV run: the `radv-rdna4-coopmat-fresh-acc` row has fresh accumulators on.
    let own = RunEnv {
        coopmat_fresh_acc: true,
        ..env(true, true, false, "AmdRdna4", "MESA_RADV")
    };
    let foreign = [
        (
            "RDNA3 XTX RADV",
            env(true, true, true, "AmdRdna3", "MESA_RADV"),
        ),
        (
            "RDNA2 Raphael RADV",
            env(false, true, true, "AmdRdna2", "MESA_RADV"),
        ),
        (
            "RDNA3 AMD Windows",
            env(true, true, true, "AmdRdna3", "AMD_PROPRIETARY"),
        ),
        (
            "RDNA4 AMD Windows",
            env(true, true, true, "AmdRdna4", "AMD_PROPRIETARY"),
        ),
        (
            "RDNA4 RADV without coopmat",
            env(false, true, false, "AmdRdna4", "MESA_RADV"),
        ),
        (
            "Xe1 ANV",
            env(false, true, true, "IntelXe1", "INTEL_OPEN_SOURCE_MESA"),
        ),
        (
            "MX550",
            env(false, true, true, "NvidiaPreTuring", "NVIDIA_PROPRIETARY"),
        ),
    ];
    let mut checked = 0;
    for defect in KNOWN_DEFECTS {
        let DeviceScope::Targeted {
            coopmat,
            i8_dot,
            coopmat_fresh_acc,
            arch: Some("AmdRdna4"),
            driver,
            ..
        } = defect.scope
        else {
            continue;
        };
        // The AMD Windows RDNA4 entries (`amd_windows_tests`) have their own scope test.
        if driver == Some("AMD_PROPRIETARY") {
            continue;
        }
        checked += 1;
        assert_eq!(
            coopmat,
            Some(true),
            "{} must keep its coopmat class",
            defect.id
        );
        assert!(i8_dot.is_some(), "{} must keep its i8_dot class", defect.id);
        assert_eq!(
            driver,
            Some("MESA_RADV"),
            "{} must keep its driver",
            defect.id
        );
        // An entry that only exists with the fresh-accumulator row overridden off applies to the
        // shipped run on neither side: it matches only the overridden one.
        let own = match coopmat_fresh_acc {
            Some(false) => {
                assert!(
                    !defect.scope.matches(&run_env_for(defect.config, &own)),
                    "{} must not apply under the fresh-accumulator row",
                    defect.id
                );
                RunEnv {
                    coopmat_fresh_acc: false,
                    ..own.clone()
                }
            }
            _ => own.clone(),
        };
        assert!(
            defect.scope.matches(&run_env_for(defect.config, &own)),
            "{} must apply to its own device",
            defect.id
        );
        for (label, env) in &foreign {
            assert!(
                !defect.scope.matches(env),
                "{} must not apply on {label}: {:?}",
                defect.id,
                defect.scope
            );
        }
    }
    assert_eq!(checked, 20, "every RX 9060 XT entry must be checked");
}

/// The Qwen3 `ub32` tail-conflict entries are kept one per device class, and each class's machine
/// prunes its own. A family is every entry for one model and configuration that excuses a
/// "conflicted op" refusal, whatever its id, so a widened or added entry shows here; the AMD
/// Windows machine's own arch-scoped entries are left to `amd_windows_tests`. No `gpu-ub32`
/// family has an entry outside those, and each `gpu-float-ub32` family has one entry per listed
/// coopmat class. RADV on RDNA4 and the AMD Windows driver have no class entry (stale on the
/// RX 9060 XT since the per-forward emulation); on the AMD Windows driver that leaves every
/// other AMD card with coopmat unexcused too, though none was run. Classes with no entry are
/// pinned at zero, among them the coverage gap of `precision-s2-gaps`: a coopmat run with no
/// driver id, a driver outside the listed ones, RADV on any arch, and so an RDNA4 card on a Mesa
/// too old to advertise `VK_EXT_shader_float8`, which is bucketed `AmdRdna3`.
///
/// Pruning a class: take it out of `CLASSES`, move its rows from `covered` to `uncovered`, and
/// where that device's cells are replayed, move the refusal to the replay's must-be-unexpected
/// list. If only one model's entry goes, make `CLASSES` and the expected counts per model first.
#[test]
fn the_qwen3_tail_conflict_entries_cover_their_classes() {
    /// The float classes both models keep an entry for.
    const CLASSES: [&str; 5] = ["amdvlk", "nvidia", "nvk", "anv", "intel-windows"];
    let float_ids = ["0.6b", "1.7b"].into_iter().flat_map(|model| {
        CLASSES
            .iter()
            .map(move |class| format!("qwen3-{model}-gpu-float-ub32-tail-conflict-{class}"))
    });
    for id in float_ids {
        assert!(
            KNOWN_DEFECTS.iter().any(|d| d.id == id),
            "{id} is missing from KNOWN_DEFECTS"
        );
    }
    /// One model and configuration's tail-conflict entries, and how many apply where.
    struct Family {
        model: &'static str,
        config: &'static str,
        /// Entries expected on each row of `covered`.
        on_class: usize,
    }
    let family = |model, config, on_class| Family {
        model,
        config,
        on_class,
    };
    let families = [
        family("Qwen3-0.6B-Q4_K_M.gguf", "gpu-ub32", 0),
        family("Qwen3-1.7B-Q4_K_M.gguf", "gpu-ub32", 0),
        family("Qwen3-0.6B-Q4_K_M.gguf", "gpu-float-ub32", 1),
        family("Qwen3-1.7B-Q4_K_M.gguf", "gpu-float-ub32", 1),
    ];
    let amd_windows_own = |d: &KnownDefect| {
        matches!(
            d.scope,
            DeviceScope::Targeted {
                arch: Some(_),
                driver: Some("AMD_PROPRIETARY"),
                ..
            }
        )
    };
    let applies = |f: &Family, device: &RunEnv| {
        KNOWN_DEFECTS
            .iter()
            .filter(|d| d.model == f.model && d.config == f.config && !amd_windows_own(d))
            .filter(|d| {
                matches!(
                    d.matcher,
                    DefectMatch::NotEmulated {
                        reason_contains: "conflicted op"
                    }
                )
            })
            .filter(|d| d.scope.matches(&run_env_for(d.config, device)))
            .count()
    };
    let env = |coopmat, arch, driver: &str| RunEnv {
        has_f16_coopmat: coopmat,
        float_coopmat: true,
        quant_coopmat: true,
        coopmat_fresh_acc: false,
        has_i8_dot: true,
        arch: Some(arch),
        driver: Some(driver.into()),
        integrated: None,
        device_id: None,
        int8: Vec::new(),
        kernel_settings_changed: false,
    };
    let covered = [
        ("RDNA3 AMDVLK", env(true, "AmdRdna3", "AMD_OPEN_SOURCE")),
        (
            "Turing proprietary",
            env(true, "NvidiaTuring", "NVIDIA_PROPRIETARY"),
        ),
        (
            "Ada proprietary",
            env(true, "NvidiaAda", "NVIDIA_PROPRIETARY"),
        ),
        ("NVK", env(true, "NvidiaTuring", "MESA_NVK")),
        ("Xe2 ANV", env(true, "IntelXe2", "INTEL_OPEN_SOURCE_MESA")),
        (
            "Xe1 Intel Windows",
            env(true, "IntelXe1", "INTEL_PROPRIETARY_WINDOWS"),
        ),
    ];
    for (label, device) in &covered {
        for f in &families {
            assert_eq!(
                applies(f, device),
                f.on_class,
                "{} {} on {label}",
                f.model,
                f.config
            );
        }
    }
    // No entry of any family: RADV on RDNA3 and RDNA4 and the AMD Windows driver (stale or never
    // run there), the coverage gap, and devices without coopmat.
    let uncovered = [
        ("RDNA4 RADV", env(true, "AmdRdna4", "MESA_RADV")),
        (
            "RDNA3 AMD Windows",
            env(true, "AmdRdna3", "AMD_PROPRIETARY"),
        ),
        (
            "RDNA4 AMD Windows",
            env(true, "AmdRdna4", "AMD_PROPRIETARY"),
        ),
        (
            "RDNA3 RADV, or RDNA4 on an old Mesa",
            env(true, "AmdRdna3", "MESA_RADV"),
        ),
        ("coopmat, no driver id", RunEnv::coopmat()),
        ("MoltenVK", env(true, "Other", "MOLTENVK")),
        ("Turnip", env(true, "Other", "MESA_TURNIP")),
        ("RADV, unclassified arch", env(true, "Other", "MESA_RADV")),
        ("RDNA2 Raphael RADV", env(false, "AmdRdna2", "MESA_RADV")),
        ("MX550", env(false, "NvidiaPreTuring", "NVIDIA_PROPRIETARY")),
        ("Xe1 ANV", env(false, "IntelXe1", "INTEL_OPEN_SOURCE_MESA")),
    ];
    for (label, device) in &uncovered {
        for f in &families {
            assert_eq!(applies(f, device), 0, "{} {} on {label}", f.model, f.config);
        }
    }
}

/// The exl3 `gpu-ub32` tail conflict was never observed on RDNA4 RADV and is gone on RDNA3 RADV
/// and on RDNA4 under AMD's Windows driver (the runs there reported the entry stale). It is
/// unconfirmed on the other coopmat device classes. Each of those keeps its own entry (to be
/// pruned by the machine that finds it stale) and the three above have none: an entry there
/// would be reported stale on every exl3 gate run. Pruning an entry also removes its class's row
/// from the list below; the last prune deletes this test.
#[test]
fn the_exl3_tail_conflict_entries_cover_each_coopmat_class_no_run_has_cleared() {
    let env = |coopmat, arch, driver: &str, coopmat_fresh_acc| RunEnv {
        has_f16_coopmat: coopmat,
        float_coopmat: true,
        quant_coopmat: true,
        coopmat_fresh_acc,
        has_i8_dot: true,
        arch: Some(arch),
        driver: Some(driver.into()),
        integrated: None,
        device_id: None,
        int8: Vec::new(),
        kernel_settings_changed: false,
    };
    let applies = |env: &RunEnv| {
        KNOWN_DEFECTS
            .iter()
            .filter(|d| d.id.starts_with("exl3-qwen3-gpu-ub32-tail-conflict-"))
            .filter(|d| d.scope.matches(&run_env_for(d.config, env)))
            .count()
    };
    for arch in ["AmdRdna3", "AmdRdna4"] {
        for (label, fresh_acc) in [("fresh acc on", true), ("fresh acc off", false)] {
            assert_eq!(
                applies(&env(true, arch, "MESA_RADV", fresh_acc)),
                0,
                "no entry may apply on {arch} RADV ({label})"
            );
        }
    }
    assert_eq!(
        applies(&env(true, "AmdRdna4", "AMD_PROPRIETARY", false)),
        0,
        "no entry may apply on RDNA4 under AMD's Windows driver"
    );
    for (label, coopmat_env) in [
        (
            "RDNA3 AMD Windows",
            env(true, "AmdRdna3", "AMD_PROPRIETARY", false),
        ),
        (
            "Turing proprietary",
            env(true, "NvidiaTuring", "NVIDIA_PROPRIETARY", false),
        ),
        (
            "Ampere proprietary",
            env(true, "NvidiaAmpere", "NVIDIA_PROPRIETARY", false),
        ),
        (
            "RDNA3 AMDVLK",
            env(true, "AmdRdna3", "AMD_OPEN_SOURCE", false),
        ),
        (
            "RDNA4 AMDVLK",
            env(true, "AmdRdna4", "AMD_OPEN_SOURCE", false),
        ),
        ("NVK", env(true, "NvidiaTuring", "MESA_NVK", false)),
    ] {
        assert_eq!(applies(&coopmat_env), 1, "exactly one entry on {label}");
    }
    for (label, no_coopmat_env) in [
        ("RDNA2 RADV", env(false, "AmdRdna2", "MESA_RADV", false)),
        (
            "RDNA2 AMD Windows",
            env(false, "AmdRdna2", "AMD_PROPRIETARY", false),
        ),
        (
            "RDNA3 RADV, coopmat masked off",
            env(false, "AmdRdna3", "MESA_RADV", false),
        ),
        (
            "RDNA3 AMD Windows, coopmat off",
            env(false, "AmdRdna3", "AMD_PROPRIETARY", false),
        ),
        (
            "NVK pre-Turing",
            env(false, "NvidiaPreTuring", "MESA_NVK", false),
        ),
        (
            "RDNA2 AMDVLK",
            env(false, "AmdRdna2", "AMD_OPEN_SOURCE", false),
        ),
        (
            "MX550",
            env(false, "NvidiaPreTuring", "NVIDIA_PROPRIETARY", false),
        ),
        (
            "Xe1 ANV",
            env(false, "IntelXe1", "INTEL_OPEN_SOURCE_MESA", false),
        ),
    ] {
        assert_eq!(applies(&no_coopmat_env), 0, "no entry on {label}");
    }
}

/// One device of the Vulkan tuning table's fixtures, as [`RunEnv`] reports it, with what the
/// table resolves on it.
#[cfg(vulkan_backend)]
struct FixtureDevice {
    id: &'static str,
    env: RunEnv,
    report: infr_vulkan::tuning::TuningReport,
}

/// The tuning table's fixture devices (`infr-vulkan/src/tuning/fixtures.toml`).
#[cfg(vulkan_backend)]
fn fixture_devices() -> Vec<FixtureDevice> {
    infr_vulkan::tuning::builtin_fixture_reports()
        .expect("the fixtures resolve")
        .into_iter()
        .map(|(id, report)| {
            let device = &report.device;
            // The two arch buckets this file's tests ask about; any other is not looked up.
            let arch = ["IntelXe1", "NvidiaPreTuring"]
                .into_iter()
                .find(|&a| device.arch == a);
            let env = RunEnv {
                has_f16_coopmat: device.matrix_units,
                float_coopmat: true,
                quant_coopmat: true,
                coopmat_fresh_acc: false,
                has_i8_dot: device.dot_accelerated,
                arch,
                driver: device.driver.clone(),
                integrated: Some(device.integrated),
                device_id: Some(device.device_id),
                int8: Vec::new(),
                kernel_settings_changed: false,
            };
            FixtureDevice { id, env, report }
        })
        .collect()
}

/// Whether `param` is on for `device`, by a row of the built-in tuning table or by its generic
/// default.
#[cfg(vulkan_backend)]
fn is_on(param: &str, device: &FixtureDevice) -> bool {
    let resolved = device
        .report
        .params
        .iter()
        .find(|p| p.key == param)
        .expect("a parameter the table knows");
    resolved.value == "true"
}

/// The Xe1 and MX550 entries are caused by a `gemv.kq_warp` row, or were measured on that row's
/// device only. Each applies to a device the table turns it on for and to no other: a wider scope
/// goes stale on the rest of the architecture bucket, and fails the gate there. And each such
/// device, or one that `gemv.kq_fma` puts on a float one-row GEMV, has an entry, though not every
/// entry: one that gains a row brings entries of its own. The ERNIE entries are left out: their
/// float Linear comes from the `mmv_mrow.max_out_f` ceiling, which every device has, not from
/// these rows.
#[cfg(vulkan_backend)]
#[test]
fn the_kq_warp_entries_apply_exactly_where_a_row_turns_it_on() {
    let devices = fixture_devices();
    let mut covered = std::collections::BTreeSet::new();
    let mut checked = 0;
    let mut kept_out = 0;
    for defect in KNOWN_DEFECTS {
        let DeviceScope::Targeted {
            arch: Some(arch @ ("IntelXe1" | "NvidiaPreTuring")),
            ..
        } = defect.scope
        else {
            continue;
        };
        if defect.backlog == "mrow-tail-mixed-phase" {
            continue;
        }
        checked += 1;
        let mut applies = 0;
        for device in devices.iter().filter(|d| d.env.arch == Some(arch)) {
            if defect.scope.matches(&device.env) {
                assert!(
                    is_on("gemv.kq_warp", device),
                    "{} applies to {}, where gemv.kq_warp is off",
                    defect.id,
                    device.id
                );
                applies += 1;
                covered.insert(device.id);
            } else {
                kept_out += 1;
            }
        }
        assert!(applies > 0, "{} applies to no fixture device", defect.id);
    }
    assert!(checked > 0, "no entry was checked");
    assert!(kept_out > 0, "no entry leaves out a device of its bucket");
    for device in devices.iter().filter(|d| d.env.arch.is_some()) {
        for param in ["gemv.kq_warp", "gemv.kq_fma"] {
            assert!(
                !is_on(param, device) || covered.contains(device.id),
                "{param} is on for {}, which has no known-defect entry",
                device.id
            );
        }
    }
}

/// The entries a clean run of `model` under `config` on `env` reports as stale.
fn stale_after_a_clean_run(model: &str, config: &str, env: &RunEnv) -> Vec<&'static str> {
    let clean: Vec<(usize, ShadowVerdict)> = (0..3)
        .map(|prompt| {
            (
                prompt,
                ShadowVerdict::Pass {
                    phases: Vec::new(),
                    routing: None,
                },
            )
        })
        .collect();
    evaluate_default_run(model, config, env, &clean, &[])
        .stale_defects
        .iter()
        .map(|d| d.id)
        .collect()
}

/// The MX550's entries hold the MX550 alone: another NVIDIA part of its architecture bucket (a GTX
/// 1650, `0x1f82`), or one whose backend does not report an id, matches none of them, and a clean
/// run there reports nothing stale. The fixtures have no other device of that bucket, so the test
/// against the tuning table cannot show this.
#[test]
fn another_pre_turing_nvidia_is_not_held_to_the_mx550_entries() {
    let mx550 = office_mx550_env();
    let others = [Some(0x1f82), None].map(|device_id| RunEnv {
        device_id,
        ..office_mx550_env()
    });
    let mut checked = 0;
    for defect in KNOWN_DEFECTS {
        if !defect.id.ends_with("-mx550") || defect.backlog == "mrow-tail-mixed-phase" {
            continue;
        }
        checked += 1;
        let stale = |env: &RunEnv| stale_after_a_clean_run(defect.model, defect.config, env);
        assert!(defect.scope.matches(&mx550), "{} on the MX550", defect.id);
        assert!(stale(&mx550).contains(&defect.id), "{}", defect.id);
        for env in &others {
            let id = env.device_id;
            assert!(!defect.scope.matches(env), "{} on {id:x?}", defect.id);
            assert!(stale(env).is_empty(), "{id:x?}: {:?}", stale(env));
        }
    }
    assert!(checked > 0, "no MX550 entry was checked");
}

/// The integrated Xe1's entries hold integrated parts alone, ERNIE's included: a discrete Arc
/// (the A750, `0x56a1`), or an Xe1 whose backend does not say which it is, matches none of them,
/// and a clean run there reports none of them stale.
#[test]
fn a_discrete_arc_is_not_held_to_the_integrated_xe1_entries() {
    let xe1 = office_xe1_env();
    let arc = RunEnv {
        integrated: Some(false),
        device_id: Some(0x56a1),
        ..office_xe1_env()
    };
    let unsaid = RunEnv {
        integrated: None,
        ..office_xe1_env()
    };
    let mut checked = 0;
    for defect in KNOWN_DEFECTS.iter().filter(|d| d.id.ends_with("-xe1")) {
        checked += 1;
        let stale = |env: &RunEnv| stale_after_a_clean_run(defect.model, defect.config, env);
        assert!(defect.scope.matches(&xe1), "{} on its device", defect.id);
        assert!(stale(&xe1).contains(&defect.id), "{}", defect.id);
        for env in [&arc, &unsaid] {
            let integrated = env.integrated;
            assert!(
                !defect.scope.matches(env),
                "{} on {integrated:?}",
                defect.id
            );
            assert!(!stale(env).contains(&defect.id), "{}", defect.id);
        }
    }
    assert!(checked > 0, "no Xe1 entry was checked");
}

#[test]
fn numeric_defect_scoped_to_prompt_zero_does_not_excuse_prompt_two() {
    let table = [KnownDefect {
        id: "prompt-zero-only",
        backlog: "shadow-gate-findings",
        model: "LFM3-1.7B-Q4_K_M.gguf",
        config: "gpu-float",
        scope: DeviceScope::Any,
        route: DefectRoute::Other,
        matcher: DefectMatch::Numeric {
            prompts: &[0],
            phase: "first",
            metric: "kl_mean",
            max_measured: 3.0e-5,
        },
        note: "prompt 0 only",
    }];
    let fail = |kl| failing(vec![numeric("first", "kl_mean", kl)]);
    let pass = || ShadowVerdict::Pass {
        phases: Vec::new(),
        routing: None,
    };

    // Prompt 0 fails within ceiling (excused); prompt 2 also fails on the same phase/metric and
    // below the same ceiling, and must NOT be excused.
    let rep_both = evaluate_run(
        &table,
        "LFM3-1.7B-Q4_K_M.gguf",
        "gpu-float",
        &RunEnv::coopmat(),
        &[(0, fail(2.8e-5)), (1, pass()), (2, fail(2.5e-5))],
        &[],
    );
    assert_eq!(rep_both.matched_known.len(), 1);
    assert_eq!(rep_both.matched_known[0].prompt, 0);
    assert_eq!(rep_both.unexpected_bound_failures.len(), 1);
    assert!(
        rep_both.unexpected_bound_failures[0].contains("prompt 2"),
        "{:?}",
        rep_both.unexpected_bound_failures
    );
    assert_eq!(rep_both.unexpected_failures.len(), 1);
    assert!(
        rep_both.stale_defects.is_empty(),
        "{:?}",
        rep_both.stale_defects
    );

    // If prompt 0 passes cleanly while prompt 2 fails, prompt 0 goes stale AND prompt 2 fails.
    let rep_p2_only = evaluate_run(
        &table,
        "LFM3-1.7B-Q4_K_M.gguf",
        "gpu-float",
        &RunEnv::coopmat(),
        &[(0, pass()), (1, pass()), (2, fail(2.5e-5))],
        &[],
    );
    assert!(rep_p2_only.matched_known.is_empty());
    assert_eq!(rep_p2_only.unexpected_failures.len(), 1);
    assert_eq!(rep_p2_only.stale_defects.len(), 1);
    assert_eq!(rep_p2_only.stale_defects[0].id, "prompt-zero-only");
    assert_eq!(rep_p2_only.stale_defects[0].prompt, Some(0));
}

#[test]
fn numeric_defect_stale_check_fires_per_scoped_prompt() {
    let table = [KnownDefect {
        id: "prompts-zero-and-two",
        backlog: "shadow-gate-findings",
        model: "LFM3-1.7B-Q4_K_M.gguf",
        config: "gpu-float",
        scope: DeviceScope::Any,
        route: DefectRoute::Other,
        matcher: DefectMatch::Numeric {
            prompts: &[0, 2],
            phase: "first",
            metric: "kl_mean",
            max_measured: 3.0e-5,
        },
        note: "prompts 0 and 2",
    }];
    let fail = |kl| failing(vec![numeric("first", "kl_mean", kl)]);
    let pass = || ShadowVerdict::Pass {
        phases: Vec::new(),
        routing: None,
    };

    // Both scoped prompts fail within ceiling -> both matched, zero stale.
    let rep_all_fail = evaluate_run(
        &table,
        "LFM3-1.7B-Q4_K_M.gguf",
        "gpu-float",
        &RunEnv::coopmat(),
        &[(0, fail(2.8e-5)), (1, pass()), (2, fail(2.5e-5))],
        &[],
    );
    assert_eq!(rep_all_fail.matched_known.len(), 2);
    assert!(rep_all_fail.unexpected_failures.is_empty());
    assert!(rep_all_fail.stale_defects.is_empty());

    // Prompt 0 still fails while prompt 2 passes cleanly -> stale check must catch prompt 2!
    let rep_p2_fixed = evaluate_run(
        &table,
        "LFM3-1.7B-Q4_K_M.gguf",
        "gpu-float",
        &RunEnv::coopmat(),
        &[(0, fail(2.8e-5)), (1, pass()), (2, pass())],
        &[],
    );
    assert_eq!(rep_p2_fixed.matched_known.len(), 1);
    assert_eq!(rep_p2_fixed.matched_known[0].prompt, 0);
    assert!(rep_p2_fixed.unexpected_failures.is_empty());
    assert_eq!(rep_p2_fixed.stale_defects.len(), 1);
    assert_eq!(rep_p2_fixed.stale_defects[0].id, "prompts-zero-and-two");
    assert_eq!(rep_p2_fixed.stale_defects[0].prompt, Some(2));
    assert!(
        rep_p2_fixed.stale_defects[0]
            .summary()
            .contains("[prompt 2]"),
        "{}",
        rep_p2_fixed.stale_defects[0].summary()
    );

    // Both scoped prompts pass cleanly -> both prompts reported stale.
    let rep_all_pass = evaluate_run(
        &table,
        "LFM3-1.7B-Q4_K_M.gguf",
        "gpu-float",
        &RunEnv::coopmat(),
        &[(0, pass()), (1, pass()), (2, pass())],
        &[],
    );
    assert!(rep_all_pass.matched_known.is_empty());
    assert!(rep_all_pass.unexpected_failures.is_empty());
    let stale_prompts: Vec<Option<usize>> = rep_all_pass
        .stale_defects
        .iter()
        .map(|s| s.prompt)
        .collect();
    assert_eq!(stale_prompts, [Some(0), Some(2)]);
}
