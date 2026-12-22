use super::*;
use crate::{Against, Cli, Cmd, TuneCmd, cli_flag_layer, exit_status};
use clap::Parser;

fn tune_check(args: &[&str]) -> Result<TuneCmd, clap::Error> {
    let argv = ["infr", "tune", "check"].iter().chain(args);
    match Cli::try_parse_from(argv)?.cmd {
        Some(Cmd::Tune { action }) => Ok(action),
        _ => panic!("`infr tune check` parsed as another command"),
    }
}

/// `infr tune check` needs a model, takes `cpu-reference` as its only reference (the
/// default), and anything else is a usage error rather than a check of something else.
#[test]
fn tune_check_takes_a_model_and_the_cpu_reference() {
    use clap::error::ErrorKind;
    let missing = tune_check(&[]).err().expect("no model is an error");
    assert_eq!(missing.kind(), ErrorKind::MissingRequiredArgument);
    assert_eq!(missing.exit_code(), 2);
    for args in [
        &["m.gguf"][..],
        &["m.gguf", "--against", "cpu-reference"],
        &[
            "--against=cpu-reference",
            "m.gguf",
            "--dev",
            "Vulkan1",
            "--json",
        ],
    ] {
        let Ok(TuneCmd::Check { model, against, .. }) = tune_check(args) else {
            panic!("{args:?} did not parse");
        };
        assert_eq!((model.as_str(), against), ("m.gguf", Against::CpuReference));
    }
    let unknown = tune_check(&["m.gguf", "--against", "cpu"])
        .err()
        .expect("an unknown reference is an error");
    assert_eq!(unknown.kind(), ErrorKind::InvalidValue);
    assert_eq!(unknown.exit_code(), 2);
    // The help states the exit statuses the command uses.
    let help = tune_check(&["--help"]).err().expect("help").to_string();
    for status in [
        format!("{EXIT_OUT_OF_TOLERANCE} outside it"),
        format!(
            "{} when the check could not run",
            exit_status(&anyhow!("x"))
        ),
        format!("{} on a usage error", unknown.exit_code()),
    ] {
        assert!(help.contains(&status), "{status:?} missing from: {help}");
    }
}

/// The exit status `main` gives each way the command can end badly: outside tolerance has
/// its own, a model with no row has the general failure's, and neither is clap's usage
/// status.
#[test]
fn tune_check_exit_statuses() {
    let out = exit_status(&anyhow::Error::from(OutOfTolerance));
    let no_row = exit_status(&no_row_error("Some-Model-Q4_K_M.gguf"));
    let usage = tune_check(&["m.gguf", "--against", "cpu"])
        .err()
        .expect("a usage error")
        .exit_code();
    assert_eq!(out, EXIT_OUT_OF_TOLERANCE);
    assert_eq!((out, no_row, usage), (3, 1, 2));
    // An error that wraps the verdict in context is still the verdict.
    let wrapped = anyhow::Error::from(OutOfTolerance).context("while checking");
    assert_eq!(exit_status(&wrapped), EXIT_OUT_OF_TOLERANCE);
}

/// `infr tune check --dev` reaches the device selection like `show --dev`, and only a Vulkan
/// device is accepted.
#[test]
fn tune_check_dev_selects_a_vulkan_device() {
    let layer = |dev: &str| {
        let action = tune_check(&["m.gguf", "--dev", dev]).expect("parses");
        cli_flag_layer(&Cmd::Tune { action })
    };
    assert_eq!(
        layer("Vulkan1").expect("a Vulkan device").device.dev,
        Some(Some("Vulkan1".to_string()))
    );
    assert!(layer("cpu").is_err());
}

/// A model with no row is an error that names the file it looked up and says nothing was
/// scored; a model with rows gets its gate runs.
#[test]
fn tune_check_refuses_a_model_with_no_row() {
    let table = table_name(Path::new("/models/Some-Model-Q4_K_M.gguf")).expect("a name");
    assert_eq!(table, "Some-Model-Q4_K_M.gguf");
    assert!(gate::runs_for(table).is_none());
    let msg = no_row_error(table).to_string();
    for part in [
        "no row for `Some-Model-Q4_K_M.gguf`",
        "not a pass",
        "Qwen3-0.6B-Q4_K_M.gguf",
        "docs/testing/gpu-tolerance.md",
    ] {
        assert!(msg.contains(part), "{part:?} missing from: {msg}");
    }
    assert!(!msg.contains("synthetic"), "{msg}");
    assert!(gate::runs_for("Qwen3-0.6B-Q4_K_M.gguf").is_some());
}

/// A repository no cache holds, for the references below.
const NO_SUCH_REPO: &str = "infr-test-no-such-org/no-such-repo";

/// A model whose file name the reference itself gives is refused for having no row before
/// anything is looked up or fetched: an explicit `.gguf` selector of a repository that is not
/// cached, and a path. A file name with rows goes on to the fetch without needing a listing
/// lookup.
#[test]
fn tune_check_refuses_before_fetching() {
    let looked_up = std::cell::Cell::new(false);
    let fetched = std::cell::Cell::new(false);
    let no_lookup = |_: &infr_hub::ModelRef| -> infr_core::error::Result<String> {
        looked_up.set(true);
        Err(infr_core::error::Error::Other(
            "the test looks up nothing".into(),
        ))
    };
    let fetch = |_: &str| -> anyhow::Result<PathBuf> {
        fetched.set(true);
        Err(anyhow!("the test fetches nothing"))
    };
    for model in [
        format!("{NO_SUCH_REPO}:Some-Model-Q4_K_M.gguf"),
        format!("{NO_SUCH_REPO}:quants/Some-Model-Q4_K_M.gguf"),
        "/no/such/dir/Some-Model-Q4_K_M.gguf".to_string(),
    ] {
        looked_up.set(false);
        fetched.set(false);
        let e = target(&model, no_lookup, fetch).expect_err("no row");
        assert!(
            e.to_string()
                .contains("no row for `Some-Model-Q4_K_M.gguf`"),
            "{model}: {e}"
        );
        assert!(!looked_up.get(), "{model} queried the hub unnecessarily");
        assert!(!fetched.get(), "{model} was fetched before it was refused");
    }
    let known = format!("{NO_SUCH_REPO}:Qwen3-0.6B-Q4_K_M.gguf");
    looked_up.set(false);
    fetched.set(false);
    let e = target(&known, no_lookup, fetch).expect_err("the fetch fails");
    assert!(e.to_string().contains("fetches nothing"), "{known}: {e}");
    assert!(!looked_up.get(), "{known} queried the hub unnecessarily");
    assert!(fetched.get(), "{known} was refused without a fetch");
}

/// An uncached `org/repo[:QUANT]` ref resolves its GGUF file name from the hub listing first:
/// a model with no tolerance row (or a listing failure, such as a safetensors-only repo) is
/// refused before `fetch` can download any blobs, while a model with a row proceeds to `fetch`.
#[test]
fn tune_check_refuses_uncached_quant_before_fetching() {
    let looked_up = std::cell::Cell::new(false);
    let fetched = std::cell::Cell::new(false);
    let fetch = |_: &str| -> anyhow::Result<PathBuf> {
        fetched.set(true);
        Err(anyhow!("the test fetches nothing"))
    };

    for model in [format!("{NO_SUCH_REPO}:Q4_K_M"), NO_SUCH_REPO.to_string()] {
        looked_up.set(false);
        fetched.set(false);
        let e = target(
            &model,
            |_| {
                looked_up.set(true);
                Ok("Some-Model-Q4_K_M.gguf".into())
            },
            fetch,
        )
        .expect_err("no row");
        assert!(
            e.to_string()
                .contains("no row for `Some-Model-Q4_K_M.gguf`"),
            "{model}: {e}"
        );
        assert!(looked_up.get(), "{model} did not query the listing");
        assert!(!fetched.get(), "{model} was fetched before it was refused");
    }

    // A listing error (for example a safetensors directory with no GGUF) is also refused before
    // `fetch` can download the repository.
    looked_up.set(false);
    fetched.set(false);
    let e = target(
        NO_SUCH_REPO,
        |_| {
            looked_up.set(true);
            Err(infr_core::error::Error::Other(
                "safetensors model directory, not a GGUF file".into(),
            ))
        },
        fetch,
    )
    .expect_err("listing failure");
    assert!(e.to_string().contains("resolving"), "{e}");
    assert!(looked_up.get());
    assert!(!fetched.get(), "fetched despite listing refusal");

    // When the listing picks a file that has tolerance rows, `target` proceeds to `fetch`.
    looked_up.set(false);
    fetched.set(false);
    let model = format!("{NO_SUCH_REPO}:Q4_K_M");
    let e = target(
        &model,
        |_| {
            looked_up.set(true);
            Ok("Qwen3-0.6B-Q4_K_M.gguf".into())
        },
        fetch,
    )
    .expect_err("the fetch fails");
    assert!(e.to_string().contains("fetches nothing"), "{e}");
    assert!(looked_up.get());
    assert!(fetched.get(), "{model} was refused without a fetch");

    // After the fetch the name is checked on the resolved file as well.
    let e = target(
        &model,
        |_| Ok("Qwen3-0.6B-Q4_K_M.gguf".into()),
        |_| Ok(PathBuf::from("/cache/Some-Model-Q4_K_M.gguf")),
    )
    .expect_err("no row");
    assert!(e.to_string().contains("no row for"), "{e}");
}

/// A precision report whose decode Linears mixed int8 and f32, with one f32 canvas Linear.
fn mixed_decode() -> PrecisionReport {
    use infr_core::precision::{
        Acc, Act, DispatchTag, Int8Block, Int8Quant, Int8Variant, OpRole, Part, Phase, Precision,
        QRound, ScaleType, Weight,
    };
    let tag = |phase, index, act, kernel| DispatchTag {
        phase,
        role: OpRole::Linear,
        op: "Linear",
        graph: 0,
        index,
        part: Part::Whole,
        prec: Some(Precision::Linear {
            act,
            weight: Weight::Widened,
            acc: Acc::F32,
        }),
        rounds: None,
        kv: None,
        kernel,
        router_row: false,
        order: None,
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
            tag(Phase::Decode, 0, int8, "native_mmv_mrow_q5_0"),
            tag(Phase::Decode, 1, Act::F32, "native_gemv_kq_fma_q4k"),
            tag(Phase::Denoise, 2, Act::F32, "native_gemm_fma"),
        ],
        &[],
        &[],
    )
}

fn report(measured: f64, failures: Vec<String>) -> CheckReport {
    CheckReport {
        row: "M.gguf".into(),
        file: "/models/M.gguf".into(),
        identity: FileIdentity {
            architecture: Some("qwen3".into()),
            name: Some("A Model".into()),
            quantized: true,
            tensors: 7,
            tensor_bytes: 4096,
        },
        device: "Vulkan0 Test GPU".into(),
        tune_hash: "abcd1234".into(),
        runs: vec![CheckSection {
            config: "gpu-float".into(),
            class: "Float".into(),
            overridden: Vec::new(),
            checks: vec![
                ("decode".into(), Check::at_most("kl_max", measured, 1e-4)),
                ("decode".into(), Check::at_least("top1_scored", 90.0, 16.0)),
            ],
            precision: Some(mixed_decode()),
        }],
        greedy: vec![CheckSection {
            config: "gpu".into(),
            class: "Int8".into(),
            overridden: Vec::new(),
            checks: vec![("tokens".into(), Check::at_most("token_misses", 0.0, 0.0))],
            precision: None,
        }],
        failures,
        not_exercised: Vec::new(),
    }
}

/// The report's verdict is the evaluation's failure list, and the text and the JSON carry
/// every check with its measured value, its bound and its own verdict.
#[test]
fn tune_check_report_says_pass_and_fail() {
    let green = report(2.5e-5, Vec::new());
    assert!(green.pass());
    let text = green.text();
    assert!(text.contains("gpu-float (Float)"), "{text}");
    assert!(text.contains("greedy decode, gpu (Int8)"), "{text}");
    assert!(
        text.contains("2.500e-5") && text.contains("<= 1.000e-4"),
        "{text}"
    );
    assert!(text.contains(">= 16"), "{text}");
    assert!(text.ends_with("verdict:  PASS\n"), "{text}");
    assert!(!text.contains("FAIL"), "{text}");
    assert!(!text.contains("not exercised"), "{text}");
    assert!(!text.contains("ran with"), "{text}");
    let j = green.json();
    assert_eq!(j["pass"], true);
    assert_eq!(j["against"], "cpu-reference");
    assert_eq!(j["tune_hash"], "abcd1234");
    let c = &j["runs"][0]["checks"][0];
    assert_eq!(
        (&c["phase"], &c["metric"], &c["limit"], &c["pass"]),
        (
            &serde_json::json!("decode"),
            &serde_json::json!("kl_max"),
            &serde_json::json!("at_most"),
            &serde_json::json!(true)
        )
    );
    assert_eq!(c["measured"], 2.5e-5);
    assert_eq!(c["bound"], 1e-4);
    assert_eq!(j["runs"][0]["checks"][1]["limit"], "at_least");
    assert_eq!(j["greedy"][0]["config"], "gpu");
    assert_eq!(j["not_exercised"], serde_json::json!([]));
    assert_eq!(j["runs"][0]["overridden"], serde_json::json!([]));
    // The precision report: in the text under its configuration, and per phase in the JSON.
    assert!(
        text.contains("  precision  decode: Int8 MIXED; linear F32 Int8/b32;"),
        "{text}"
    );
    assert!(text.contains("native_gemv_kq_fma_q4k=F32"), "{text}");
    let om = &j["runs"][0]["precision"];
    assert_eq!(om["decode"]["mixed"], true);
    assert_eq!(om["decode"]["effective"], "Int8");
    assert_eq!(om["decode"]["router"], serde_json::json!([]));
    assert_eq!(om["prefill"]["effective"], serde_json::Value::Null);
    assert_eq!(om["prefill"]["router"], serde_json::json!([]));
    assert!(text.contains("  precision  denoise: F32;"), "{text}");
    assert_eq!(om["denoise"]["effective"], "F32");
    assert_eq!(om["denoise"]["linear"], serde_json::json!(["F32"]));
    assert_eq!(j["greedy"][0]["precision"], serde_json::Value::Null);

    // An exempt f32 router populates `router`, and a dense Linear over an F32-stored weight
    // `f32_weight`, in `phase_json` without flipping `mixed`.
    {
        use infr_core::precision::{
            Acc, Act, DispatchTag, Int8Block, Int8Quant, Int8Variant, OpRole, Part, Phase,
            Precision, QRound, ScaleType, Weight,
        };
        let int8_prec = Precision::Linear {
            act: Act::Int8 {
                quant: Int8Quant {
                    block: Int8Block::B32,
                    variant: Int8Variant::Plain,
                    scale: ScaleType::F16,
                    rounding: QRound::TiesEven,
                },
                fused: false,
            },
            weight: Weight::Int8Codes {
                min: infr_core::precision::MinSum::Stored,
            },
            acc: Acc::I32,
        };
        let f32_weight = Precision::Linear {
            act: Act::F32,
            weight: Weight::F32,
            acc: Acc::F32,
        };
        let r = PrecisionReport::from_tags(
            &[
                DispatchTag {
                    phase: Phase::Prefill,
                    role: OpRole::Router,
                    op: "MoeFfn",
                    graph: 0,
                    index: 0,
                    part: Part::Router,
                    prec: Some(f32_weight),
                    rounds: None,
                    kv: None,
                    kernel: "native_gemv_f32_mrow8_v4",
                    router_row: true,
                    order: None,
                },
                DispatchTag {
                    phase: Phase::Prefill,
                    role: OpRole::Linear,
                    op: "MoeFfn",
                    graph: 0,
                    index: 0,
                    part: Part::ExpertsGateUp,
                    prec: Some(int8_prec),
                    rounds: None,
                    kv: None,
                    kernel: "native_gemm_mmq_q4k_xp",
                    router_row: false,
                    order: None,
                },
                // A dense Linear over an F32-stored weight: exempt from `mixed` as well.
                DispatchTag {
                    phase: Phase::Prefill,
                    role: OpRole::Linear,
                    op: "Linear",
                    graph: 0,
                    index: 1,
                    part: Part::Whole,
                    prec: Some(f32_weight),
                    rounds: None,
                    kv: None,
                    kernel: "native_gemv_f32_v4",
                    router_row: true,
                    order: None,
                },
            ],
            &[],
            &[],
        );
        let pj = phase_json(&r.prefill);
        assert_eq!(pj["mixed"], false);
        assert_eq!(pj["router"], serde_json::json!(["F32"]));
        assert_eq!(pj["linear"], serde_json::json!(["Int8/b32"]));
        assert_eq!(pj["f32_weight"], serde_json::json!(["native_gemv_f32_v4"]));
    }

    let red = report(
        3.0e-3,
        vec!["gpu-float prompt 1 decode: KL 3.0000e-3 at position 40 over 1.0000e-4".into()],
    );
    assert!(!red.pass());
    let text = red.text();
    assert!(text.ends_with("verdict:  FAIL\n"), "{text}");
    assert!(text.contains("outside tolerance:"), "{text}");
    assert!(text.contains("at position 40"), "{text}");
    let line = text
        .lines()
        .find(|l| l.contains("kl_max"))
        .expect("the KL line");
    assert!(line.ends_with("FAIL"), "{line}");
    let j = red.json();
    assert_eq!(j["pass"], false);
    assert_eq!(j["runs"][0]["checks"][0]["pass"], false);
    assert_eq!(j["failures"].as_array().map(Vec::len), Some(1));
}

/// A limit that does not bind is marked so in the text and the JSON, and does not decide the
/// verdict.
#[test]
fn tune_check_report_marks_a_limit_that_does_not_bind() {
    let mut r = report(3.0e-3, Vec::new());
    for (_, c) in &mut r.runs[0].checks {
        c.binding = false;
    }
    let text = r.text();
    let line = |metric: &str| {
        text.lines()
            .find(|l| l.contains(metric))
            .unwrap_or_else(|| panic!("no {metric} line: {text}"))
    };
    assert!(line("kl_max").ends_with("over (not binding)"), "{text}");
    assert!(line("top1_scored").ends_with("ok (not binding)"), "{text}");
    // The greedy check's rule binds.
    assert!(line("token_misses").ends_with(" ok"), "{text}");
    assert!(text.ends_with("verdict:  PASS\n"), "{text}");
    let j = r.json();
    assert_eq!(j["runs"][0]["checks"][0]["pass"], false);
    assert_eq!(j["runs"][0]["checks"][0]["binding"], false);
    assert_eq!(j["greedy"][0]["checks"][0]["binding"], true);
    assert_eq!(j["pass"], true);
}

/// The report says how the row was found and what the file says of itself, which settings a
/// configuration ran without, and what the verdict does not cover, in the text (the last
/// beside the verdict) and in the JSON.
#[test]
fn tune_check_report_says_what_was_scored_and_what_was_not() {
    let mut r = report(2.5e-5, Vec::new());
    r.runs[0].overridden = vec![Overridden {
        path: "device.ubatch".into(),
        set: "77".into(),
        ran: "32".into(),
    }];
    r.not_exercised = vec!["M: no chained run is compared".into()];
    let text = r.text();
    assert!(
        text.starts_with("row:      M.gguf (matched by file name only)\n"),
        "{text}"
    );
    assert!(text.contains("file:     /models/M.gguf\n"), "{text}");
    for part in ["architecture qwen3", "\"A Model\"", "quantized weights"] {
        assert!(text.contains(part), "{part:?} missing from: {text}");
    }
    let lines: Vec<&str> = text.lines().collect();
    let at = |what: &str| {
        lines
            .iter()
            .position(|l| l.contains(what))
            .unwrap_or_else(|| panic!("{what:?} missing from: {text}"))
    };
    // The setting a configuration ran without is under that configuration's title.
    assert_eq!(
        at("ran with device.ubatch = 32, not the 77"),
        at("gpu-float (Float)") + 1
    );
    // What was not exercised is the block right above the verdict.
    assert_eq!(at("no chained run is compared") + 1, at("verdict:  PASS"));
    assert_eq!(at("not exercised") + 1, at("no chained run is compared"));
    let j = r.json();
    assert_eq!(
        j["row"],
        serde_json::json!({ "model": "M.gguf", "matched_by": "file name" })
    );
    assert_eq!(j["file"]["path"], "/models/M.gguf");
    assert_eq!(j["file"]["architecture"], "qwen3");
    assert_eq!(j["file"]["quantized"], true);
    assert_eq!(
        j["runs"][0]["overridden"],
        serde_json::json!([{ "path": "device.ubatch", "set": "77", "ran": "32" }])
    );
    assert_eq!(
        j["not_exercised"],
        serde_json::json!(["M: no chained run is compared"])
    );
    assert_eq!(j["pass"], true);
}

/// A phase's conflicts and inconsistent dispatches reach `--json`, each with its op and what
/// disagreed.
#[test]
fn the_json_names_conflicts_and_inconsistent_dispatches() {
    use infr_core::precision::{
        Acc, Act, DispatchTag, Inconsistent, OpRole, Part, Phase, Precision, Weight,
    };
    let prec = |act| Precision::Linear {
        act,
        weight: Weight::Widened,
        acc: Acc::F32,
    };
    let tag = |act, kernel| DispatchTag {
        phase: Phase::Decode,
        role: OpRole::Linear,
        op: "Linear",
        graph: 7,
        index: 3,
        part: Part::Whole,
        prec: Some(prec(act)),
        rounds: None,
        kv: None,
        kernel,
        router_row: false,
        order: None,
    };
    let bad = Inconsistent {
        phase: Phase::Decode,
        op: "Linear",
        graph: 7,
        index: 3,
        kernel: "gemv",
        declared: prec(Act::F32),
        read: None,
        weight: None,
    };
    let r = PrecisionReport::from_tags(
        &[tag(Act::F32, "gemv"), tag(Act::F16, "coopvec")],
        &[],
        &[bad],
    );
    let j = phase_json(&r.decode);
    assert_eq!(
        j["conflicts"],
        serde_json::json!([{"graph": "0000000000000007", "index": 3, "part": "Whole"}])
    );
    let i = &j["inconsistent"][0];
    assert_eq!(
        (&i["op"], &i["index"], &i["kernel"]),
        (
            &serde_json::json!("Linear"),
            &serde_json::json!(3),
            &serde_json::json!("gemv")
        )
    );
    assert_eq!(i["graph"], "0000000000000007");
    assert_eq!(i["read"], serde_json::Value::Null);
    assert_eq!(i.get("weight"), Some(&serde_json::Value::Null), "{i}");
    assert!(i["declared"].as_str().unwrap().contains("F32"), "{i}");
    assert_eq!(j["inconsistent"].as_array().unwrap().len(), 1);
}
