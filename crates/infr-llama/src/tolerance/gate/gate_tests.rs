use super::configs::config;
use super::evaluate::{
    classify_emulated_error, emulated_lines, tail_without_boundary, without_int8_kernels,
};
use super::*;
use crate::EngineConfig;
use crate::seam::{ForcedLogits, ForcedOn};
use crate::tolerance::table::lookup_in;
use crate::tolerance::{PathClass, RunScore, TABLE, lookup};
use PathClass::{Float, FloatNoCoopmat, Int8, KvQ8};
use anyhow::anyhow;
use infr_core::precision::PrecisionReport;

/// A failed emulated run is a refusal only when the table refused it: another error, with or
/// without a refusal on record beside it, stays an error.
#[test]
fn an_emulated_run_failure_that_is_not_a_refusal_stays_an_error() {
    use crate::seam::{EmulationRefused, relabel_refusal};
    let refusal = || anyhow!(EmulationRefused("op 3 filed no Router".into()));
    assert!(matches!(
        classify_emulated_error(refusal().context("cpu reference run")),
        Ok(EmulatedOutcome::NotEmulated(why)) if why.contains("filed no Router")
    ));
    let disk = anyhow!("write the entry: no space left on device");
    let err = classify_emulated_error(disk).expect_err("an I/O error is not a refusal");
    assert!(format!("{err:#}").contains("no space left"), "{err:#}");
    let verify = anyhow!("reference cache verify: the entry differs");
    assert!(classify_emulated_error(verify).is_err());

    // The runner's stringified backend error is relabelled when it is the recorded
    // refusal, and left alone when it is anything else.
    let why = "cpu backend: the emulated GPU run filed no Router".to_string();
    let same = relabel_refusal(anyhow!("{why}"), Some(why.clone()));
    assert!(same.downcast_ref::<EmulationRefused>().is_some());
    let other = relabel_refusal(
        anyhow!("cpu backend: a slice past the end of a buffer"),
        Some(why),
    );
    assert!(other.downcast_ref::<EmulationRefused>().is_none());
    assert!(classify_emulated_error(other).is_err());
    let none = relabel_refusal(anyhow!("anything"), None);
    assert!(none.downcast_ref::<EmulationRefused>().is_none());
}

/// The log of a reference computing in a declared order sets both offsets side by side, the
/// declared run's first; without one it says nothing of offsets.
#[test]
fn a_declared_runs_log_gives_the_offset_to_both_references() {
    // One row of two logits per phase, `test`'s second logit `d` off the reference's; the
    // logit deviation is taken about each row's mean, so it reads `d / 2`.
    let scored = |d: f32| {
        let phase = |positions: &[usize]| {
            let mut s = RunScore::new(0.05);
            s.add_rows(&[1.0, 0.0], &[1.0, d], 2, positions).unwrap();
            s
        };
        Scored {
            first: phase(&[0]),
            prefill: phase(&[1]),
            decode: phase(&[2]),
            denoise: RunScore::new(0.05),
        }
    };
    let outcome = |f32_offset: Option<Box<Scored>>| EmulatedOutcome::Scored {
        scored: Box::new(scored(0.125)),
        offset: Box::new(scored(0.25)),
        f32_offset,
        floor: Box::default(),
        routing: None,
    };
    let f32_scored = scored(0.5);
    let plain = emulated_lines("m", &f32_scored, &outcome(None));
    assert!(!plain.contains("offset"), "{plain}");
    let both = emulated_lines("m", &f32_scored, &outcome(Some(Box::new(scored(0.0625)))));
    assert!(both.starts_with(&plain), "{both}");
    let line = both
        .split_once("offset from the f32 reference")
        .and_then(|(_, rest)| rest.lines().find(|l| l.contains("logit dev")))
        .expect("an offset line");
    let figures: Vec<f64> = line
        .split_whitespace()
        .filter_map(|w| w.parse().ok())
        .collect();
    assert_eq!(figures, [0.125, 0.03125, 0.125, 0.03125], "{line}");
}

/// The run lists are read off the table's rows: every row of a model is the row of one of
/// its runs, and every run names a configuration and has a row.
#[test]
fn every_row_is_scored_by_its_models_runs() {
    for e in TABLE {
        let runs = runs_for(e.model).expect("a model with a row has runs");
        assert!(
            runs.iter().any(|r| r.1 == e.class),
            "no run of {} is scored against its {:?} row: {runs:?}",
            e.model,
            e.class
        );
        for (name, class) in runs {
            assert!(gpu_config(name).is_ok(), "{name} names no configuration");
            assert!(
                lookup(e.model, class).is_some(),
                "{}: the run {name} has no {class:?} row",
                e.model
            );
        }
    }
    assert_eq!(runs_for("not-in-the-table.gguf"), None);
}

/// Under an opt-in YaRN the float runs are kept (and gated via [`GateMode::Emulated`]) and
/// the quantized runs are named as skipped; with the file's own rope every run is kept, for
/// every model's list, short prompts and deep.
#[test]
fn under_yarn_the_float_runs_are_kept_and_the_rest_skipped() {
    use infr_core::config::{RopeCfg, RopeScaling};
    let yarn = RopeCfg {
        scaling: RopeScaling::Yarn,
        scale: Some(4.0),
        ..RopeCfg::default()
    };
    let mut seen = Vec::new();
    let lists = TABLE
        .iter()
        .map(|e| (e.model, runs_for(e.model)))
        .chain(DEEP_TABLE.iter().map(|e| (e.model, deep_runs_for(e.model))))
        .filter_map(|(model, runs)| runs.map(|r| (model, r)));
    let mut n_lists = 0;
    for (model, runs) in lists {
        n_lists += 1;
        let plain = runs_under_rope(&runs, &RopeCfg::default());
        assert_eq!(plain.runs, runs, "{model}: the file's rope keeps every run");
        assert!(plain.skipped.is_empty());
        let RopeRuns {
            runs: kept,
            skipped: left,
        } = runs_under_rope(&runs, &yarn);
        assert!(!kept.is_empty(), "{model}: YaRN leaves no run: {runs:?}");
        assert!(
            kept.iter()
                .all(|r| matches!(r.1, PathClass::Float | PathClass::FloatNoCoopmat)),
            "{model}: YaRN keeps float compute on a float KV cache only: {kept:?}"
        );
        assert_eq!(kept.len() + left.len(), runs.len());
        for (name, class) in &runs {
            let dropped = matches!(class, PathClass::Int8 | PathClass::KvQ8);
            assert_eq!(left.contains(name), dropped, "{model}: {name} ({class:?})");
            seen.push(*class);
        }
    }
    assert!(n_lists > 0, "no run list was checked");
    for class in [
        PathClass::Float,
        PathClass::FloatNoCoopmat,
        PathClass::Int8,
        PathClass::KvQ8,
    ] {
        assert!(seen.contains(&class), "no model has a {class:?} run");
    }
}

/// A run fits a granted context at least as long as the one it asks for, and is refused,
/// by name and with both figures, below it.
#[test]
fn capacity_verdict_refuses_a_context_short_of_the_run() {
    let need = crate::seam::forced_want_ctx(16449, 32);
    assert_eq!(capacity_verdict("gpu", need, need), Ok(()));
    assert_eq!(capacity_verdict("gpu", need + 1, need), Ok(()));
    let why = capacity_verdict("gpu-kv-q8-float", 5120, need).unwrap_err();
    assert!(
        why.contains("gpu-kv-q8-float") && why.contains("5120") && why.contains(&need.to_string()),
        "{why}"
    );
    assert!(capacity_verdict("gpu", need - 1, need).is_err());
}

/// The lists themselves, name and class of every run, for every model the gate scores: the
/// ones its tests were written against by hand before the lists were derived, and the
/// models added since (Llama-3.2-1B, Qwen3-1.7B, Ternary-Bonsai-2-2B, GLM-4.7-Flash and the
/// synthetic latent-attention model).
#[test]
fn run_lists_of_the_gated_models() {
    let quant = vec![
        ("gpu", Int8),
        ("gpu-ub32", Int8),
        ("gpu-float", Float),
        ("gpu-float-ub32", Float),
        ("gpu-float-static", Float),
    ];
    let float = vec![
        ("gpu", Float),
        ("gpu-ub32", Float),
        ("gpu-float-static", Float),
    ];
    let mut quant_kv = quant.clone();
    quant_kv.push(("gpu-kv-q8-float", KvQ8));
    let nocoopmat = [
        ("gpu-float-nocoopmat", FloatNoCoopmat),
        ("gpu-float-nocoopmat-ub32", FloatNoCoopmat),
        ("gpu-float-nocoopmat-static", FloatNoCoopmat),
    ];
    // gemma-3 and GLM-4.7-Flash: a quantized model with a FloatNoCoopmat row.
    let mut quant_nocoopmat = quant.clone();
    quant_nocoopmat.extend(nocoopmat);
    let mut float_nocoopmat = float.clone();
    float_nocoopmat.extend(nocoopmat);
    let expected = [
        ("Qwen3-0.6B-Q4_K_M.gguf", &quant_kv),
        ("Qwen3-1.7B-Q4_K_M.gguf", &quant_kv),
        ("Llama-3.2-1B-Instruct-Q4_K_M.gguf", &quant_kv),
        ("Ternary-Bonsai-2-2B-Q2_0.gguf", &quant_kv),
        ("gemma-3-1b-it-Q4_K_M.gguf", &quant_nocoopmat),
        ("Qwen3.5-0.8B-Q4_K_M.gguf", &quant),
        ("LFM3-1.7B-Q4_K_M.gguf", &quant),
        ("ERNIE-4.5-0.3B-PT-Q4_K_M.gguf", &quant),
        ("LFM3-1.7B-F16.gguf", &float),
        ("ERNIE-4.5-0.3B-PT-F16.gguf", &float),
        ("exl3-qwen3-0.6b-3.0bpw", &float),
        ("Ternary-Bonsai-2-2B-PQ2_0.gguf", &quant_kv),
        ("Ternary-Bonsai-2-2B-PTQ1_0.gguf", &quant),
        ("Bonsai-1.7B-Q1_0.gguf", &quant),
        ("synthetic-f32", &float),
        ("synthetic-f16", &float),
        ("synthetic-moe", &float),
        ("GLM-4.7-Flash-Q2_K.gguf", &quant_nocoopmat),
        ("synthetic-mla", &float_nocoopmat),
    ];
    for (model, runs) in expected {
        assert_eq!(runs_for(model).as_ref(), Some(runs), "{model}");
    }
    // Every model of the table is one of the above: a new row's runs get pinned here too.
    for e in TABLE {
        assert!(
            expected.iter().any(|(m, _)| *m == e.model),
            "{} has rows and no pinned run list",
            e.model
        );
    }
}

/// The deep runs are read off the deep rows as the short ones are off theirs: every deep row
/// is scored by a run, every run names a configuration and has a deep row, and the lists of
/// the models with deep rows are the ones written here.
#[test]
fn every_deep_row_is_scored_by_its_models_deep_runs() {
    for e in DEEP_TABLE {
        let runs = deep_runs_for(e.model).expect("a model with a deep row has deep runs");
        assert!(
            runs.iter().any(|r| r.1 == e.class),
            "no deep run of {} is scored against its {:?} row: {runs:?}",
            e.model,
            e.class
        );
        for (name, class) in runs {
            assert!(gpu_config(name).is_ok(), "{name} names no configuration");
            assert!(
                lookup_in(DEEP_TABLE, e.model, class).is_some(),
                "{}: the deep run {name} has no {class:?} row",
                e.model
            );
        }
    }
    let quant = [
        ("gpu", Int8),
        ("gpu-float", Float),
        ("gpu-float-ub32", Float),
    ];
    let with = |extra: (&'static str, PathClass)| {
        let mut v = quant.to_vec();
        v.push(extra);
        v
    };
    let expected = [
        ("Qwen3-0.6B-Q4_K_M.gguf", with(("gpu-kv-q8-float", KvQ8))),
        (
            "gemma-3-1b-it-Q4_K_M.gguf",
            with(("gpu-float-nocoopmat", FloatNoCoopmat)),
        ),
        ("Qwen3.5-0.8B-Q4_K_M.gguf", quant.to_vec()),
    ];
    for (model, runs) in &expected {
        assert_eq!(deep_runs_for(model).as_ref(), Some(runs), "{model}");
    }
    for e in DEEP_TABLE {
        assert!(
            expected.iter().any(|(m, _)| *m == e.model),
            "{} has deep rows and no pinned run list",
            e.model
        );
    }
    assert_eq!(deep_runs_for("synthetic-f32"), None);
}

/// An Int8-class run that scored no int8-activation kernel is reported as not exercising its
/// row: the config mask off, and every int8 route turned off by tuning while the dot stays on
/// (what the run's dispatch report says). A run that did score int8 kernels, another class and
/// another backend are not that report.
#[test]
fn an_int8_run_without_an_int8_kernel_is_reported() {
    use infr_core::precision::{Int8Act, Math, PhaseMath};
    let run = |precision: Option<PrecisionReport>, i8_dot: bool| ForcedLogits {
        positions: Vec::new(),
        logits: Vec::new(),
        vocab: 0,
        prefill_rows: 0,
        denoise_rows: 0,
        seq: Vec::new(),
        kernels: Vec::new(),
        i8_dot,
        f16_coopmat: false,
        float_coopmat: false,
        quant_coopmat: false,
        coopmat_fresh_acc: false,
        device_arch: None,
        device_driver: None,
        device_integrated: None,
        device_id: None,
        routing: None,
        chunk_starts: Vec::new(),
        precision,
        shape: crate::seam::GraphShape::default(),
    };
    // What a run with an int8 route on reports: an int8 Linear in its prefill phase, or only in
    // its denoise phase.
    let int8 = {
        let mut prefill = PhaseMath::default();
        prefill.linear.push(Math::Int8(Int8Act::Block32));
        PrecisionReport {
            prefill,
            ..Default::default()
        }
    };
    let int8_denoise = {
        let mut denoise = PhaseMath::default();
        denoise.linear.push(Math::Int8(Int8Act::Block32));
        PrecisionReport {
            denoise,
            ..Default::default()
        }
    };
    assert!(!without_int8_kernels(
        ForcedOn::Vulkan,
        Int8,
        &run(Some(int8), true)
    ));
    assert!(!without_int8_kernels(
        ForcedOn::Vulkan,
        Int8,
        &run(Some(int8_denoise), true)
    ));
    // The dot on and the report float-only: every int8 route was tuned off.
    assert!(without_int8_kernels(
        ForcedOn::Vulkan,
        Int8,
        &run(Some(Default::default()), true)
    ));
    // The mask off, with and without a report to read.
    assert!(without_int8_kernels(
        ForcedOn::Vulkan,
        Int8,
        &run(Some(Default::default()), false)
    ));
    assert!(without_int8_kernels(
        ForcedOn::Vulkan,
        Int8,
        &run(None, false)
    ));
    assert!(!without_int8_kernels(
        ForcedOn::Vulkan,
        Int8,
        &run(None, true)
    ));
    // A float run and a CPU run are scored against other rows, or on no int8 kernel at all.
    assert!(!without_int8_kernels(
        ForcedOn::Vulkan,
        Float,
        &run(None, false)
    ));
    assert!(!without_int8_kernels(
        ForcedOn::Cpu,
        Int8,
        &run(None, false)
    ));
}

/// A tail with a chunk boundary inside it is exercised, one without is reported, and a run that
/// scored its whole prompt is never reported.
#[test]
fn a_tail_without_a_chunk_boundary_is_reported() {
    let run = |positions: std::ops::Range<usize>, chunk_starts: Vec<usize>| ForcedLogits {
        prefill_rows: positions.len(),
        denoise_rows: 0,
        positions: positions.collect(),
        logits: Vec::new(),
        vocab: 0,
        seq: Vec::new(),
        kernels: Vec::new(),
        i8_dot: false,
        f16_coopmat: false,
        float_coopmat: false,
        quant_coopmat: false,
        coopmat_fresh_acc: false,
        device_arch: None,
        device_driver: None,
        device_integrated: None,
        device_id: None,
        routing: None,
        chunk_starts,
        precision: None,
        shape: crate::seam::GraphShape::default(),
    };
    let line = tail_without_boundary("gpu", 0, &run(100..120, vec![0, 64]));
    assert!(line.is_some_and(|l| l.contains("100") && l.contains("119")));
    assert_eq!(
        tail_without_boundary("gpu", 0, &run(100..120, vec![0, 64, 110])),
        None
    );
    // A chunk that starts at the tail's first row has its first row scored too.
    assert_eq!(
        tail_without_boundary("gpu", 0, &run(100..120, vec![0, 100])),
        None
    );
    assert!(tail_without_boundary("gpu", 0, &run(100..120, vec![0, 120])).is_some());
    assert_eq!(
        tail_without_boundary("gpu", 0, &run(0..120, vec![0, 64])),
        None
    );
}

/// A file is held to what its name's rows say of the weights: quantized for a model with an
/// Int8 row, float for one without.
#[test]
fn a_file_of_the_other_kind_is_refused() {
    let file = |quantized| FileIdentity {
        architecture: None,
        name: None,
        quantized,
        tensors: 0,
        tensor_bytes: 0,
    };
    assert!(check_file("Qwen3-0.6B-Q4_K_M.gguf", &file(true)).is_ok());
    let e = check_file("Qwen3-0.6B-Q4_K_M.gguf", &file(false)).expect_err("a float file");
    assert!(e.contains("another file under that name"), "{e}");
    assert!(check_file("LFM3-1.7B-F16.gguf", &file(false)).is_ok());
    assert!(check_file("LFM3-1.7B-F16.gguf", &file(true)).is_err());
    assert!(check_file("not-in-the-table.gguf", &file(true)).is_ok());
}

/// A run that names no configuration, and a class the model has no row of, are errors, not
/// panics.
#[test]
fn unknown_names_are_errors() {
    assert!(gpu_config("gpu").is_ok());
    assert!(gpu_config("gpu-nope").is_err());
    assert!(entry(TABLE, "synthetic-f32", Float).is_ok());
    assert!(entry(TABLE, "synthetic-f32", Int8).is_err());
    assert!(entry(TABLE, "not-in-the-table.gguf", Float).is_err());
}

/// The float runs keep the int8 coopmat K-quant GEMM off whatever a user layer set: their pin
/// is what the resolver's order (level, then given order) picks over `INFR_TUNE` and `--set`
/// turning it on. `tuning::tests::precedence::a_code_pin_wins_over_every_user_level` holds
/// the resolver to the same order.
#[test]
fn the_float_runs_pin_the_int8_coopmat_gemm_off_over_the_user() {
    let user = EngineConfig::load_from_layers(&[
        infr_core::config::env::parse(&|k| {
            (k == "INFR_TUNE").then(|| "gemm_i8cm_kq.enabled=true".to_string())
        })
        .expect("environment layer"),
        infr_core::config::cli::parse_reporting(&infr_core::config::ConfigOverrides {
            sets: vec!["kernels.vulkan.tune.gemm_i8cm_kq.enabled=true".to_string()],
            ..Default::default()
        })
        .expect("command-line layer")
        .0,
    ]);
    for name in ["gpu-float", "gpu-float-nocoopmat"] {
        let mut ran = user.clone();
        (gpu_config(name).expect("a configuration").edit)(&mut ran);
        assert_eq!(
            ran.kernels.vulkan.tune.value_for("gemm_i8cm_kq.enabled"),
            Some("false"),
            "{name}"
        );
    }
}

/// A tuning pin overrides a user setting slot by slot, by the resolver's qualifier rule: an
/// unqualified pin covers the user's qualified setting, a qualified pin covers only its own
/// qualifier of the user's unqualified one, and a pin on another qualifier leaves the user's
/// qualified setting alone.
#[test]
fn a_tuning_pin_overrides_by_qualifier_slot() {
    let user = |raw: &str| {
        EngineConfig::load_from_layers(&[infr_core::config::env::parse(&|k| {
            (k == "INFR_TUNE").then(|| raw.to_string())
        })
        .expect("environment layer")])
    };
    let over = |edit: fn(&mut EngineConfig), user: &EngineConfig| {
        overridden(&config("test", edit), user)
            .into_iter()
            .map(|o| (o.path, o.set, o.ran))
            .collect::<Vec<_>>()
    };
    let row = |slot: &str, set: &str, ran: &str| {
        (
            format!("kernels.vulkan.tune.{slot}"),
            set.to_string(),
            ran.to_string(),
        )
    };
    let unqualified: fn(&mut EngineConfig) =
        |c| c.kernels.vulkan.tune.pin("mmv_mw.decode_int8", "false");
    let on_q6k: fn(&mut EngineConfig) = |c| {
        c.kernels
            .vulkan
            .tune
            .pin("mmv_mw.decode_int8@q6_k", "false")
    };
    assert_eq!(
        over(unqualified, &user("mmv_mw.decode_int8@q6_k=true")),
        [row("mmv_mw.decode_int8@q6_k", "true", "false")]
    );
    assert_eq!(
        over(on_q6k, &user("mmv_mw.decode_int8=true")),
        [row("mmv_mw.decode_int8@q6_k", "true", "false")]
    );
    assert_eq!(over(on_q6k, &user("mmv_mw.decode_int8@q4_k=true")), []);
    assert_eq!(
        over(unqualified, &user("mmv_mw.decode_int8=true")),
        [row("mmv_mw.decode_int8", "true", "false")]
    );
}

/// What a configuration's edit writes over a setting is reported, with both values; a
/// setting the edit leaves alone, one at its default, and one the edit sets to the same
/// value are not.
#[test]
fn overridden_settings_are_the_ones_the_edit_wrote_over() {
    let over = |name: &str, user: &EngineConfig| -> Vec<(String, String, String)> {
        overridden(gpu_config(name).expect("a configuration"), user)
            .into_iter()
            .map(|o| (o.path, o.set, o.ran))
            .collect()
    };
    let default = EngineConfig::default();
    for c in GPU_CONFIGS {
        assert_eq!(overridden(c, &default), [], "{}", c.name);
    }
    let mut user = EngineConfig::default();
    user.device.ubatch = Some(77);
    kv_types(&mut user, "f16", "q4_0");
    user.kernels.vulkan.replay = false;
    assert_eq!(over("gpu", &user), []);
    assert_eq!(
        over("gpu-ub32", &user),
        [(
            "device.ubatch".to_string(),
            "77".to_string(),
            SMALL_UBATCH.to_string()
        )]
    );
    // The static run sets `replay` to what the user already has.
    assert_eq!(over("gpu-float-static", &user), []);
    // Both halves of the KV pair the user gave are replaced by the q8 pair.
    let kv = over("gpu-kv-q8-float", &user);
    let paths: Vec<&str> = kv.iter().map(|o| o.0.as_str()).collect();
    assert_eq!(paths, ["kv.type_k", "kv.type_v"], "{kv:?}");
    assert!(kv.iter().all(|o| o.1 != o.2), "{kv:?}");
    // An int8 route mask the user turned off is left as set by the int8-free runs, which turn
    // it off too.
    let mut user = EngineConfig::default();
    user.kernels.vulkan.mrow = false;
    assert_eq!(over("gpu-float", &user), []);
    // A user's tuning value is overridden only where the edit pins that same parameter: the
    // float runs pin `gemm_i8cm_kq.enabled` and leave `attn_flash.splits` in effect.
    let tuned = |raw: &str| {
        EngineConfig::load_from_layers(&[infr_core::config::env::parse(&|k| {
            (k == "INFR_TUNE").then(|| raw.to_string())
        })
        .expect("environment layer")])
    };
    let user = tuned("attn_flash.splits=2");
    assert_eq!(over("gpu-float", &user), []);
    let user = tuned("attn_flash.splits=2,gemm_i8cm_kq.enabled=true");
    assert_eq!(
        over("gpu-float", &user),
        [(
            "kernels.vulkan.tune.gemm_i8cm_kq.enabled".to_string(),
            "true".to_string(),
            "false".to_string()
        )]
    );
}

#[test]
fn a_case_naming_a_prompt_it_does_not_have_is_refused() {
    let gguf = crate::seam::model::bench_placement_tests::tiny_llama_gguf("emulated-prompts");
    let mut case = Case {
        model: crate::SeamModel::load_with(gguf.path(), None, Default::default()).expect("load"),
        prompts: Vec::new(),
        batched_prefill: true,
        chains: true,
        decode_refusal: None,
        chat_prompt: None,
        tail: None,
        deep_emulate: false,
        emulated_prompts: EmulatedPrompts::All,
        denoise: Vec::new(),
        emulated_only: false,
    };
    for (indices, said) in [
        (&[0][..], "names prompt 0 to emulate, and has 0 prompts"),
        (&[][..], "names no prompt to emulate"),
    ] {
        case.emulated_prompts = EmulatedPrompts::Only { indices, why: "" };
        let refused = Reference::new(&case).map(|_| ()).expect_err(said);
        assert!(refused.to_string().contains(said), "{refused:#}");
    }
}
