//! Data-type offset report verification and generator.
//!
//! Normal CI runs verify that the checked-in `crates/infr-llama/src/tolerance/offsets.toml`
//! matches the live prompts, data-type profiles, and schema, and that every recorded offset stays
//! within its depth-invariant per-data-type budget — plus negative tests (stale inputs, over-budget
//! offsets) and an end-to-end synthetic-model round-trip test.
//!
//! To regenerate `crates/infr-llama/src/tolerance/offsets.toml` from cached models on disk:
//!
//! ```text
//! INFR_UPDATE_OFFSETS=1 cargo nextest run -p infr-llama --release --test tolerance_offsets \
//!   --run-ignored all --no-capture -E 'test(=generate_tolerance_offsets)'
//! ```

#[expect(
    dead_code,
    unused_imports,
    reason = "this program uses a part of the shared module"
)]
#[path = "support/forced.rs"]
mod forced;

use infr_core::DType;
use infr_llama::tolerance::gate::DEEP_DEPTH;
use infr_llama::tolerance::offsets::{
    DataTypeProfile, OffsetPhase, OffsetPrompt, OffsetReport, budget, build_report,
};
use infr_testkit::gguf::{Fill, TempGguf};
use std::path::PathBuf;

/// The checked-in `offsets.toml` must parse cleanly, match every live input (prompts, deep fixture,
/// schema, and every data-type profile's exact emulation/KV specification), include both short and
/// 16K deep prompt suites, keep every `f32` row at exact `0.0`, and stay within every
/// per-data-type budget.
#[test]
fn checked_in_offset_report_matches_inputs_and_budgets() {
    let report = OffsetReport::checked_in().expect("parse checked-in offsets.toml");
    let errs = report.verify();
    assert!(
        errs.is_empty(),
        "checked-in offsets.toml failed verification:\n  {}",
        errs.join("\n  ")
    );
    assert!(
        report
            .entries
            .iter()
            .any(|e| e.prompt == OffsetPrompt::Short),
        "checked-in offsets.toml has no short-prompt entries"
    );
    assert!(
        report
            .entries
            .iter()
            .any(|e| e.prompt == OffsetPrompt::Deep16k),
        "checked-in offsets.toml has no 16K deep-prompt entries"
    );
    let f32_rows: Vec<_> = report
        .entries
        .iter()
        .filter(|e| e.profile == DataTypeProfile::F32)
        .collect();
    assert!(!f32_rows.is_empty(), "no f32 reference anchor rows");
    for row in f32_rows {
        assert_eq!(row.kl_max, 0.0, "{row:?}");
        assert_eq!(row.kl_mean, 0.0, "{row:?}");
        assert_eq!(row.widest_miss, 0.0, "{row:?}");
        assert_eq!(row.top1_agree, row.top1_scored, "{row:?}");
    }
}

/// Any drift in recorded inputs (prompts digest, profile fingerprint/spec, schema constants, or
/// missing entries) must be refused by `verify_inputs`.
#[test]
fn offset_report_input_mismatch_is_refused() {
    let base = OffsetReport::checked_in().expect("parse checked-in offsets.toml");
    assert!(base.verify_inputs().is_empty());

    // 1. Stale prompts_digest.
    let mut stale_prompts = base.clone();
    stale_prompts.inputs.prompts_digest = "0".repeat(64);
    let errs = stale_prompts.verify_inputs();
    assert!(
        errs.iter().any(|e| e.contains("prompts_digest")),
        "expected prompts_digest failure, got {errs:?}"
    );

    // 2. Stale profile fingerprint.
    let mut stale_fp = base.clone();
    stale_fp.inputs.profiles[1].fingerprint = "f".repeat(64);
    let errs = stale_fp.verify_inputs();
    assert!(
        errs.iter().any(|e| e.contains("fingerprint mismatch")),
        "expected fingerprint failure, got {errs:?}"
    );

    // 3. Stale profile spec line.
    let mut stale_spec = base.clone();
    "tampered spec line".clone_into(&mut stale_spec.inputs.profiles[2].spec[0]);
    let errs = stale_spec.verify_inputs();
    assert!(
        errs.iter().any(|e| e.contains("spec mismatch")),
        "expected spec failure, got {errs:?}"
    );

    // 4. Stale deep_depth / first_rows / schema_version.
    let mut stale_depth = base.clone();
    stale_depth.inputs.deep_depth += 1;
    assert!(
        stale_depth
            .verify_inputs()
            .iter()
            .any(|e| e.contains("deep_depth"))
    );

    let mut stale_schema = base.clone();
    stale_schema.inputs.schema_version += 1;
    assert!(
        stale_schema
            .verify_inputs()
            .iter()
            .any(|e| e.contains("schema_version"))
    );

    // 5. Missing matrix row.
    let mut missing_row = base.clone();
    missing_row.entries.pop();
    assert!(
        missing_row
            .verify_inputs()
            .iter()
            .any(|e| e.contains("missing entry"))
    );

    // 6. Duplicate entry.
    let mut dup_row = base.clone();
    let dup = dup_row.entries[0].clone();
    dup_row.entries.insert(1, dup);
    assert!(
        dup_row
            .verify_inputs()
            .iter()
            .any(|e| e.contains("duplicate entry"))
    );

    // 7. Unexpected entry for a model not declared in `inputs.model`.
    let mut extra_row = base.clone();
    let mut extra = extra_row.entries[0].clone();
    "undeclared-model.gguf".clone_into(&mut extra.model);
    extra_row.entries.push(extra);
    assert!(
        extra_row
            .verify_inputs()
            .iter()
            .any(|e| e.contains("unexpected entry"))
    );

    // 8. `from_toml` refuses unknown keys (at root and inside `[[entry]]`) and non-finite floats.
    let base_toml = base.to_toml();
    let with_root_unknown = format!("bogus_key = 1\n{base_toml}");
    let err = OffsetReport::from_toml(&with_root_unknown).unwrap_err();
    assert!(
        format!("{err:#}").contains("unknown key"),
        "expected unknown key error, got {err:#}"
    );
    let with_entry_unknown = base_toml.replacen("[[entry]]\n", "[[entry]]\nbogus = 1\n", 1);
    let err = OffsetReport::from_toml(&with_entry_unknown).unwrap_err();
    assert!(
        format!("{err:#}").contains("unknown key"),
        "expected entry unknown key error, got {err:#}"
    );
    for non_finite in ["nan", "inf"] {
        let with_non_finite =
            base_toml.replacen("kl_max = 0.0\n", &format!("kl_max = {non_finite}\n"), 1);
        let err = OffsetReport::from_toml(&with_non_finite).unwrap_err();
        assert!(
            format!("{err:#}").contains("non-finite"),
            "expected non-finite error for {non_finite}, got {err:#}"
        );
    }
}

/// Every budgeted failure mode (kl_max, kl_mean, top-1 disagreement, non-zero f32 anchor,
/// near-tie mismatch, MoE routing flips) must fail `verify_budgets`.
#[test]
fn offset_over_budget_fails() {
    let base = OffsetReport::checked_in().expect("parse checked-in offsets.toml");
    assert!(base.verify_budgets().is_empty());

    // 1. kl_max over budget (on both short and deep-16k entries).
    for kind in [OffsetPrompt::Short, OffsetPrompt::Deep16k] {
        let mut over = base.clone();
        let entry = over
            .entries
            .iter_mut()
            .find(|e| e.prompt == kind && e.profile == DataTypeProfile::Int8)
            .expect("int8 entry");
        let lim = budget(entry.profile, entry.phase).kl_max;
        entry.kl_max = lim * 1.01 + 1e-6;
        let errs = over.verify_budgets();
        assert!(
            errs.iter().any(|e| e.contains("kl_max")),
            "{kind}: expected kl_max failure, got {errs:?}"
        );
    }

    // 2. kl_mean over budget.
    let mut over_mean = base.clone();
    let entry = over_mean
        .entries
        .iter_mut()
        .find(|e| e.profile == DataTypeProfile::F16Operand && e.phase == OffsetPhase::Decode)
        .expect("f16-operand decode entry");
    entry.kl_mean = budget(entry.profile, entry.phase).kl_mean * 1.5 + 1e-6;
    assert!(
        over_mean
            .verify_budgets()
            .iter()
            .any(|e| e.contains("kl_mean"))
    );

    // 3. top-1 disagreement above near-tie margin.
    let mut top1_miss = base.clone();
    let entry = top1_miss
        .entries
        .iter_mut()
        .find(|e| e.top1_scored > 0)
        .expect("entry with scored top1 positions");
    entry.top1_agree -= 1;
    assert!(
        top1_miss
            .verify_budgets()
            .iter()
            .any(|e| e.contains("top1 disagreement"))
    );

    // 4. Non-zero f32 anchor.
    let mut bad_f32 = base.clone();
    let entry = bad_f32
        .entries
        .iter_mut()
        .find(|e| e.profile == DataTypeProfile::F32)
        .expect("f32 entry");
    entry.kl_max = 1e-9;
    assert!(
        bad_f32
            .verify_budgets()
            .iter()
            .any(|e| e.contains("kl_max") || e.contains("f32"))
    );

    // 5. Mismatched near-tie margin.
    let mut bad_near = base.clone();
    bad_near.entries[0].near_tie_margin += 0.1;
    assert!(
        bad_near
            .verify_budgets()
            .iter()
            .any(|e| e.contains("near_tie_margin"))
    );

    // 6. MoE routing flips over budget, flips > scored, vacuous route_scored, and routing on
    //    non-decode phase.
    let mut bad_route = base.clone();
    let entry = bad_route
        .entries
        .iter_mut()
        .find(|e| e.profile == DataTypeProfile::Int8 && e.phase == OffsetPhase::Decode)
        .expect("int8 decode entry");
    let share = budget(entry.profile, entry.phase).route_near_tie_share;
    entry.route_flips = Some(1);
    entry.route_scored = Some(32);
    entry.route_near_tie_share = Some(share);
    assert!(
        bad_route
            .verify_budgets()
            .iter()
            .any(|e| e.contains("routing flips"))
    );

    let mut flips_gt_scored = base.clone();
    let entry = flips_gt_scored
        .entries
        .iter_mut()
        .find(|e| e.profile == DataTypeProfile::Int8 && e.phase == OffsetPhase::Decode)
        .expect("int8 decode entry");
    entry.route_flips = Some(20);
    entry.route_scored = Some(16);
    entry.route_near_tie_share = Some(share);
    assert!(
        flips_gt_scored
            .verify_budgets()
            .iter()
            .any(|e| e.contains("exceeds route_scored"))
    );

    let mut vacuous_route = base.clone();
    let entry = vacuous_route
        .entries
        .iter_mut()
        .find(|e| e.profile == DataTypeProfile::Int8 && e.phase == OffsetPhase::Decode)
        .expect("int8 decode entry");
    entry.route_flips = Some(0);
    entry.route_scored = Some(4);
    entry.route_near_tie_share = Some(share);
    assert!(
        vacuous_route
            .verify_budgets()
            .iter()
            .any(|e| e.contains("routing check is vacuous"))
    );

    let mut route_on_prefill = base.clone();
    let entry = route_on_prefill
        .entries
        .iter_mut()
        .find(|e| e.profile == DataTypeProfile::Int8 && e.phase == OffsetPhase::Prefill)
        .expect("int8 prefill entry");
    entry.route_flips = Some(0);
    entry.route_scored = Some(32);
    entry.route_near_tie_share = Some(budget(entry.profile, entry.phase).route_near_tie_share);
    assert!(
        route_on_prefill
            .verify_budgets()
            .iter()
            .any(|e| e.contains("only allowed on decode entries"))
    );

    // 7. Anti-vacuity: `top1_scored < MIN_TOP1_SCORED` on prefill and decode must fail.
    for phase in [OffsetPhase::Prefill, OffsetPhase::Decode] {
        let mut vacuous = base.clone();
        let entry = vacuous
            .entries
            .iter_mut()
            .find(|e| e.profile == DataTypeProfile::Int8 && e.phase == phase)
            .expect("int8 entry");
        entry.top1_scored = 4;
        entry.top1_agree = 4;
        let errs = vacuous.verify_budgets();
        assert!(
            errs.iter().any(|e| e.contains("top-1 check is vacuous")),
            "{phase}: expected vacuity failure, got {errs:?}"
        );
    }

    // 8. `top1_scored > positions` must fail.
    let mut scored_gt_pos = base.clone();
    let entry = scored_gt_pos
        .entries
        .iter_mut()
        .find(|e| e.profile == DataTypeProfile::Int8 && e.phase == OffsetPhase::Decode)
        .expect("int8 decode entry");
    entry.top1_scored = entry.positions + 1;
    entry.top1_agree = entry.top1_scored;
    assert!(
        scored_gt_pos
            .verify_budgets()
            .iter()
            .any(|e| e.contains("exceeds positions"))
    );

    // 9. Contradictory `top1_agree == top1_scored` with `widest_miss > near_tie_margin` must fail.
    let mut contradictory = base.clone();
    let entry = contradictory
        .entries
        .iter_mut()
        .find(|e| e.profile == DataTypeProfile::Int8 && e.phase == OffsetPhase::Prefill)
        .expect("int8 prefill entry");
    entry.top1_agree = entry.top1_scored;
    entry.widest_miss = entry.near_tie_margin + 0.25;
    assert!(
        contradictory
            .verify_budgets()
            .iter()
            .any(|e| e.contains("contradictory entry"))
    );
}

/// End-to-end CPU-only CI test on synthetic quantized llama and synthetic MoE models:
/// verifies exact `0.0` for `f32`, non-zero finite offsets for every quantized/narrow profile,
/// MoE routing fields on the MoE model, byte-identical determinism across two runs, TOML
/// round-trip fidelity, and passing `verify_inputs()`.
#[test]
fn synthetic_model_generates_deterministic_offset_report_within_budgets() {
    let q8_file = TempGguf::write(
        "offsets-synth-q8",
        &forced::synthetic_llama(Fill::Quant(DType::Q8_0)),
    );
    let mut q8 = forced::open_file(q8_file, true, true);
    // Keep CI fast while still exceeding `FIRST_ROWS + MIN_TOP1_SCORED` so `prefill` clears the
    // anti-vacuity threshold (`20 - 1 - 2 = 17 >= 16`) and every phase (`first`, `prefill`,
    // `decode`) is exercised.
    q8.prompts = vec![(0..20).map(|i| ((i * 7 + 3) % 64) as u32).collect()];

    let moe_file = TempGguf::write("offsets-synth-moe", &forced::synthetic_moe());
    let mut moe = forced::open_file(moe_file, true, false);
    moe.prompts = vec![(0..12).map(|i| ((i * 5 + 1) % 64) as u32).collect()];

    let cases = [
        ("synthetic-q8", OffsetPrompt::Short, &*q8),
        ("synthetic-moe", OffsetPrompt::Short, &*moe),
    ];
    let report1 = build_report(&cases, None, &mut |_| {}).expect("build synthetic report 1");
    let report2 = build_report(&cases, None, &mut |_| {}).expect("build synthetic report 2");

    let toml1 = report1.to_toml();
    let toml2 = report2.to_toml();
    assert_eq!(
        toml1, toml2,
        "offset report generation is not deterministic"
    );

    let parsed = OffsetReport::from_toml(&toml1).expect("round-trip parse synthetic TOML");
    assert_eq!(parsed, report1, "TOML round-trip altered the report");

    let input_errs = parsed.verify_inputs();
    assert!(
        input_errs.is_empty(),
        "synthetic report failed verify_inputs:\n  {}",
        input_errs.join("\n  ")
    );

    // Every f32 entry must be exact 0.0.
    for e in parsed
        .entries
        .iter()
        .filter(|e| e.profile == DataTypeProfile::F32)
    {
        assert_eq!(e.kl_max, 0.0, "{e:?}");
        assert_eq!(e.kl_mean, 0.0, "{e:?}");
        assert_eq!(e.top1_agree, e.top1_scored, "{e:?}");
    }

    // Every non-f32 profile on the quantized llama must produce a finite, strictly positive offset
    // on at least one phase (confirming none of the profiles is a no-op).
    for profile in DataTypeProfile::ALL
        .into_iter()
        .filter(|&p| p != DataTypeProfile::F32)
    {
        let rows: Vec<_> = parsed
            .entries
            .iter()
            .filter(|e| e.model == "synthetic-q8" && e.profile == profile)
            .collect();
        assert_eq!(rows.len(), 3, "{profile}: expected first, prefill, decode");
        assert!(
            rows.iter()
                .all(|r| r.kl_max.is_finite() && r.kl_mean.is_finite()),
            "{profile}: non-finite KL"
        );
        assert!(
            rows.iter().any(|r| r.kl_max > 0.0),
            "{profile}: produced zero KL across all phases (no-op profile?)"
        );
    }

    // The synthetic MoE model must record routing fields on every decode row.
    let moe_rows: Vec<_> = parsed
        .entries
        .iter()
        .filter(|e| e.model == "synthetic-moe")
        .collect();
    assert_eq!(moe_rows.len(), DataTypeProfile::ALL.len());
    for row in &moe_rows {
        assert_eq!(row.phase, OffsetPhase::Decode);
        assert!(row.route_flips.is_some(), "{row:?}: missing route_flips");
        assert!(row.route_scored.is_some(), "{row:?}: missing route_scored");
        assert!(
            row.route_near_tie_share.is_some(),
            "{row:?}: missing route_near_tie_share"
        );
    }

    // Verify `verify_budgets()` on the `f32` anchor rows of both synthetic models (non-`f32`
    // synthetic rows use random weights whose sensitivity differs from real checkpoints and are
    // checked for finite non-zero offsets above).
    let f32_only = OffsetReport {
        inputs: parsed.inputs.clone(),
        entries: parsed
            .entries
            .iter()
            .filter(|e| e.profile == DataTypeProfile::F32)
            .cloned()
            .collect(),
    };
    assert!(
        f32_only.verify_budgets().is_empty(),
        "{:?}",
        f32_only.verify_budgets()
    );
}

/// Regenerates `crates/infr-llama/src/tolerance/offsets.toml` from cached models on disk.
///
/// Models covered:
/// - `Qwen3-0.6B-Q4_K_M.gguf`: `short` and `deep-16k`
/// - `gemma-3-1b-it-Q4_K_M.gguf`: `short` and `deep-16k`
/// - `Qwen3-1.7B-Q4_K_M.gguf`: `short`
/// - `Bonsai-1.7B-Q1_0.gguf`: `short`
#[test]
#[ignore = "generator: set INFR_UPDATE_OFFSETS=1 with cached models on disk"]
fn generate_tolerance_offsets() {
    if infr_testkit::switch(
        "INFR_UPDATE_OFFSETS",
        std::env::var_os("INFR_UPDATE_OFFSETS"),
    ) != Some(true)
    {
        infr_testkit::note_skip(
            &"set INFR_UPDATE_OFFSETS=1 to regenerate \
             crates/infr-llama/src/tolerance/offsets.toml",
        );
        return;
    }

    let specs: &[(&str, bool)] = &[
        ("qwen3-0.6b", true),
        ("gemma3-1b", true),
        ("qwen3-1.7b", false),
        ("bonsai-1.7b-q1_0", false),
    ];

    let mut opened = Vec::new();
    for &(key, include_deep) in specs {
        let name = forced::table_name(key);
        let short_case = forced::open_case(key).unwrap_or_else(|| {
            panic!("model `{key}` ({name}) is not in the local HF cache; pull it first")
        });
        // Use the clean default engine configuration (matching `forced::reference_case`) so local
        // GPU env knobs never leak into the CPU reference cache key.
        let short_ref = forced::reference_case(&short_case);
        opened.push((name, OffsetPrompt::Short, short_ref));
        if include_deep {
            let deep_case = forced::open_deep_case(key, DEEP_DEPTH)
                .unwrap_or_else(|| panic!("model `{key}` ({name}) failed to open deep case"));
            let deep_ref = forced::reference_case(&deep_case);
            opened.push((name, OffsetPrompt::Deep16k, deep_ref));
        }
    }

    let case_refs: Vec<(&str, OffsetPrompt, &infr_llama::tolerance::gate::Case)> = opened
        .iter()
        .map(|(name, kind, case)| (*name, *kind, case))
        .collect();
    let cache = forced::ref_cache();
    let report =
        build_report(&case_refs, cache, &mut |e| eprintln!("{e}")).expect("generate offset report");

    let out_path = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("src")
        .join("tolerance")
        .join("offsets.toml");
    let toml_text = report.to_toml();
    std::fs::write(&out_path, &toml_text)
        .unwrap_or_else(|e| panic!("write {}: {e}", out_path.display()));
    eprintln!(
        "wrote {} ({} entries across {} models)",
        out_path.display(),
        report.entries.len(),
        report.inputs.models.len()
    );

    let errs = report.verify();
    assert!(
        errs.is_empty(),
        "generated offset report failed verification:\n  {}",
        errs.join("\n  ")
    );
}
