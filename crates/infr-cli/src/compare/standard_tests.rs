use super::*;
use crate::compare::record::{RunHost, RunProbe};
use crate::compare::reps::{DEPTH_NOTE, DEPTH_NOTE_UNMATCHED, MAX_RUN_REPS};
use crate::compare::writer::DEVICE_TABLE_HEADER;

pub(in crate::compare) struct TestDir(pub std::path::PathBuf);

impl TestDir {
    pub(in crate::compare) fn new(tag: &str) -> Self {
        let dir = infr_testkit::unique_path(&std::env::temp_dir(), tag, "");
        std::fs::create_dir_all(&dir).expect("create TestDir");
        Self(dir)
    }

    pub(in crate::compare) fn path(&self) -> &Path {
        &self.0
    }
}

impl Drop for TestDir {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.0);
    }
}

pub(in crate::compare) fn test_probe() -> RunProbe {
    RunProbe {
        start_utc: "20261230T000000Z".to_string(),
        start_load: Some(0.5),
        command: vec!["infr".into(), "compare".into(), "--standard".into()],
        host: RunHost {
            os: Some("Linux 6.12".into()),
            cpu: Some("Test CPU".into()),
            ram_bytes: Some(16 * 1024 * 1024 * 1024),
            label: None,
        },
        fork: None,
        checkout_commit: None,
        gatr_perf_what: None,
        config_file: None,
        tuning_hash: None,
        tuning_match_key: None,
        set_overrides: Vec::new(),
        infr_tune: Vec::new(),
        utc_reader: || "20261230T000100Z".to_string(),
        load_reader: || Some(0.5),
    }
}

/// A run that counts `rates`: one warm-up rep of 2 s, then they.
fn run_of(rates: &[f64]) -> Run {
    let reps = std::iter::once(1.0)
        .chain(rates.iter().copied())
        .map(|ts| Rep { ts, secs: 2.0 })
        .collect();
    Run::new(&Cell::pp(512, 0), reps, 1)
}

fn ran(rounds: &[&[f64]]) -> Side {
    Side::Ran(rounds.iter().map(|r| run_of(r)).collect())
}

#[test]
fn a_cell_runs_infr_llama_llama_infr() {
    let mut order = Vec::new();
    let (infr, llama) = run_cell(ABBA, |tool| {
        order.push(tool);
        Ok(run_of(&[order.len() as f64]))
    });
    assert_eq!(order, [Tool::Infr, Tool::Llama, Tool::Llama, Tool::Infr]);
    // infr ran 1st and 4th, llama.cpp 2nd and 3rd.
    assert_eq!(infr, ran(&[&[1.0], &[4.0]]));
    assert_eq!(llama, ran(&[&[2.0], &[3.0]]));
}

#[test]
fn a_failing_tool_is_recorded_and_the_other_still_runs() {
    let mut calls = Vec::new();
    let (infr, llama) = run_cell(ABBA, |tool| {
        calls.push(tool);
        match tool {
            Tool::Infr => Err(Failure::Memory),
            Tool::Llama => Ok(run_of(&[10.0, 20.0])),
        }
    });
    assert_eq!(infr, Side::NotRun("not run: memory".into()));
    assert_eq!(llama, ran(&[&[10.0, 20.0], &[10.0, 20.0]]));
    // infr is not retried after its first failure.
    assert_eq!(calls, [Tool::Infr, Tool::Llama, Tool::Llama]);
}

#[test]
fn a_failure_in_the_second_round_keeps_the_first_and_says_so() {
    let mut infr_runs = 0;
    let (infr, llama) = run_cell(ABBA, |tool| match tool {
        Tool::Llama => Ok(run_of(&[50.0])),
        Tool::Infr => {
            infr_runs += 1;
            if infr_runs == 1 {
                Ok(run_of(&[100.0, 102.0]))
            } else {
                Err(Failure::Memory)
            }
        }
    });
    assert_eq!(
        infr,
        Side::Partial(vec![run_of(&[100.0, 102.0])], "memory".into())
    );
    assert_eq!(llama, ran(&[&[50.0], &[50.0]]));
    let row = CellRow {
        model: "m".into(),
        quant: "q".into(),
        shape: "pp512@d0".into(),
        at_depth: false,
        matched: false,
        load: None,
        infr,
        llama,
    };
    // The figure from the round that ran is shown, labelled, and no ratio is drawn from half
    // the rounds.
    assert_eq!(
        row.table_row(),
        "| m | q | pp512@d0 | 101 (partial: memory) | 50.0 | - | 1 |"
    );
    assert_eq!(row.to_json()["infr"]["status"], "partial");
    assert_eq!(row.to_json()["infr"]["failure"], "memory");
    assert_eq!(row.to_json()["ratio"], Value::Null);
}

#[test]
fn a_partial_figure_names_its_cause_without_repeating_not_run() {
    let rounds = vec![run_of(&[100.0, 102.0])];
    assert_eq!(
        Side::Partial(rounds.clone(), Failure::Memory.cause()).text(),
        "101 (partial: memory)"
    );
    assert_eq!(
        Side::Partial(rounds, Failure::Error("boom | bang".into()).cause()).text(),
        "101 (partial: error: boom / bang)"
    );
}

#[test]
fn the_figure_is_the_mean_of_the_rounds_counted_reps_and_keeps_full_precision() {
    let side = ran(&[&[100.0, 101.0, 102.0], &[103.0, 104.0, 105.5]]);
    assert_eq!(side.avg(), Some((101.0 + 312.5 / 3.0) / 2.0));
    assert_eq!(side.text(), "103");
    assert_eq!(side.spread(), "100-106");
    assert_eq!(side.to_json()["avg"], json!((101.0 + 312.5 / 3.0) / 2.0));
    let rep = &side.to_json()["rounds"][0]["reps"];
    assert_eq!(rep[0], json!({ "t_s": 1.0, "secs": 2.0, "counted": false }));
    assert_eq!(rep[1]["counted"], true);
    assert_eq!(
        side.to_json()["drift"],
        Value::Null,
        "too few reps to compare"
    );
    assert_eq!(side.first_reps(), "1.0, 1.0");
    assert_eq!(ran(&[&[12.34]]).text(), "12.3");
}

/// The error `infr bench` exits with when no KV cache fits, in the format of
/// `crates/infr-llama/src/seam/model/ctx_fit.rs` ("this model cannot be served on this
/// device"): the phrase is on the first line of a message that runs on for lines.
fn no_kv_fits_stderr() -> String {
    let lines = [
        "\u{1b}[2m2026-12-14T07:41:51Z\u{1b}[0m \u{1b}[33m WARN\u{1b}[0m ctx clamp (measured): 16912 -> 2048 tokens",
        "Error: this model cannot be served on this device: no usable KV cache fits.",
        "  requested context   : 16912 tokens",
        "  fits at F16/F16 KV : 0 tokens",
        "  KV cache needed     : 1.88 GiB at 16912 tokens in F16/F16 KV",
        "  free after weights  : 0.57 GiB (1.50 GiB allocatable, heap - 0.00 GiB resident weights - 0.60 GiB upload staging beyond the reserve - 0.25 GiB held for the driver's own later allocations)",
        "Try a smaller window (--ctx N / INFR_CTX=N), an explicit q8_0 cache (INFR_KV_TYPE_K=q8_0 INFR_KV_TYPE_V=q8_0), the CPU backend (INFR_DEV=cpu), or a smaller quant of the model. The cache could not be spilled to system RAM here: kv.overflow (INFR_KV_OVERFLOW) is on by default, so it was turned off, or this device cannot spill (unified memory, or no VK_EXT_memory_budget).",
    ];
    lines.join("\n")
}

#[test]
fn failures_are_classified_from_the_whole_of_what_the_tools_say() {
    let stderr = no_kv_fits_stderr();
    assert_eq!(classify_infr(&stderr), Failure::Memory);
    // `ModelBench::infr_json` keeps the last `BENCH_STDERR_LINES` lines, which no longer hold
    // the phrase: classifying that tail is what reported this as an error.
    let tail: Vec<&str> = stderr
        .lines()
        .rev()
        .take(crate::compare::BENCH_STDERR_LINES)
        .collect();
    assert!(
        !tail.join("\n").contains("no usable KV cache fits"),
        "the fixture must be longer than the tail the other path keeps"
    );
    // The clamp refusal, as `deep-err-infr-*` captured it.
    assert_eq!(
        classify_infr(
            "WARN ctx clamp (measured): 16912 -> 2048 tokens\nError: prompt 16385 + gen 0 exceeds the session KV capacity 2048\n"
        ),
        Failure::Memory
    );
    assert_eq!(
        classify_infr("WARN x\nError: unknown arch\n"),
        Failure::Error("Error: unknown arch".into())
    );
    let llama = "ggml_vulkan: Device memory allocation of size 1072693248 failed.\n\
                 ggml_vulkan: vk::Device::allocateMemory: ErrorOutOfDeviceMemory\n\
                 llama_init_from_model: failed to initialize the context: failed to allocate buffer for kv cache\n\
                 llama_bench: error: failed to create context with model 'x.gguf'\n";
    assert_eq!(classify_llama(llama), Failure::Memory);
    assert_eq!(
        classify_llama("llama_bench: error: invalid parameter\n"),
        Failure::Error("llama_bench: error: invalid parameter".into())
    );
    assert_eq!(classify_llama(""), Failure::Error("no output".into()));
    assert_eq!(
        Failure::Error("a | b".into()).reason(),
        "error: a / b",
        "a table cell holds no pipe"
    );
}

const INFR_JSON: &str = r#"[{"avg_ts": 1356.56, "reps_ts": [1353.29, 1356.00, 1360.38], "workload": "llama-bench", "ubatch": 512, "ubatch_pinned": false, "kv_k": "f16", "kv_v": "f16", "submit_cap": 21}]"#;

/// `llama-bench -o json` rows: the field names its `json_printer` writes, with a distractor
/// row beside the one asked for.
const LLAMA_JSON: &str = r#"[
{"build_commit": "d8c5a344f", "build_number": 7500, "cpu_info": "cpu", "gpu_info": "NVIDIA GeForce MX550", "backends": "Vulkan", "model_filename": "m.gguf", "model_type": "qwen3 0.6B Q4_K - Medium", "model_size": 396705792, "model_n_params": 596049920, "n_batch": 2048, "n_ubatch": 512, "n_threads": 8, "type_k": "f16", "type_v": "f16", "n_gpu_layers": 999, "flash_attn": -1, "n_prompt": 512, "n_gen": 0, "n_depth": 0, "test_time": "2026-12-15T00:00:00Z", "avg_ns": 1, "stddev_ns": 1, "avg_ts": 9999.0, "stddev_ts": 1.0, "samples_ns": [51205, 51205, 51205], "samples_ts": [9999.0, 9999.0, 9999.0]},
{"build_commit": "d8c5a344f", "build_number": 7500, "cpu_info": "cpu", "gpu_info": "NVIDIA GeForce MX550", "backends": "Vulkan", "model_filename": "m.gguf", "model_type": "qwen3 0.6B Q4_K - Medium", "model_size": 396705792, "model_n_params": 596049920, "n_batch": 2048, "n_ubatch": 512, "n_threads": 8, "type_k": "f16", "type_v": "f16", "n_gpu_layers": 999, "flash_attn": -1, "n_prompt": 2048, "n_gen": 256, "n_depth": 16384, "test_time": "2026-12-15T00:00:00Z", "avg_ns": 1, "stddev_ns": 1, "avg_ts": 1229.374319, "stddev_ts": 15.2, "samples_ns": [1840873, 1887178, 1895236], "samples_ts": [1251.58, 1220.87, 1215.68]}
]"#;

fn rates(reps: &[Rep]) -> Vec<f64> {
    reps.iter().map(|r| r.ts).collect()
}

#[test]
fn an_infr_bench_row_gives_its_reps_and_placement() {
    let cell = Cell::pp(512, 0);
    let (reps, row) = parse_infr_output(&cell, 3, true, INFR_JSON.as_bytes(), "").unwrap();
    assert_eq!(rates(&reps), [1353.29, 1356.00, 1360.38]);
    assert_eq!(row["ubatch"], 512);
    assert_eq!(row["kv_k"], "f16");
    assert_eq!(
        parse_infr_output(&cell, 3, false, b"", &no_kv_fits_stderr()).unwrap_err(),
        Failure::Memory,
        "a failed child is classified from its whole stderr"
    );
    assert!(matches!(
        parse_infr_output(&cell, 3, true, b"not json", ""),
        Err(Failure::Error(_))
    ));
    assert!(matches!(
        parse_infr_output(&cell, 3, true, br#"[{"avg_ts": 1.0}]"#, ""),
        Err(Failure::Error(_))
    ));
}

#[test]
fn a_llama_bench_row_is_picked_by_its_shape_and_gives_its_samples() {
    let cell = Cell::pg(2048, 256, 16384);
    let (reps, row) = parse_llama_output(&cell, 3, LLAMA_JSON.as_bytes(), "").unwrap();
    assert_eq!(rates(&reps), [1251.58, 1220.87, 1215.68]);
    assert_eq!(row["build_commit"], "d8c5a344f");
    assert_eq!(row["n_ubatch"], 512);
    // A shape the run printed no row for.
    assert!(matches!(
        parse_llama_output(&Cell::tg(128, 0), 3, LLAMA_JSON.as_bytes(), ""),
        Err(Failure::Error(_))
    ));
    // No JSON at all: the cause is on stderr.
    assert_eq!(
        parse_llama_output(
            &cell,
            3,
            b"",
            "ggml_vulkan: vk::Device::allocateMemory: ErrorOutOfDeviceMemory\n"
        )
        .unwrap_err(),
        Failure::Memory
    );
}

fn row(infr: Side, llama: Side) -> CellRow {
    CellRow {
        model: "Qwen3-0.6B".into(),
        quant: "Q4_K_M".into(),
        shape: "pp512@d0".into(),
        at_depth: false,
        matched: false,
        load: Some(0.5),
        infr,
        llama,
    }
}

#[test]
fn a_table_row_has_the_plan_s_seven_columns() {
    let r = row(ran(&[&[2764.0]]), ran(&[&[2649.0]]));
    assert_eq!(
        r.table_row(),
        "| Qwen3-0.6B | Q4_K_M | pp512@d0 | 2764 | 2649 | 1.043 | 1 |"
    );
    assert_eq!(
        DEVICE_TABLE_HEADER
            .lines()
            .next()
            .unwrap()
            .matches('|')
            .count(),
        8,
        "seven columns"
    );
    assert_eq!(
        r.detail_row(),
        "| Qwen3-0.6B | pp512@d0 | 2764-2764 | 2649-2649 | 1.0 | 1.0 | - | - | 0.50 |"
    );
}

#[test]
fn a_cell_that_did_not_run_stays_in_the_table() {
    let none = || Side::NotRun("not run: context".into());
    assert_eq!(
        row(none(), none()).table_row(),
        "| Qwen3-0.6B | Q4_K_M | pp512@d0 | not run: context | not run: context | - | 1 |"
    );
    // One tool's figure is kept, the ratio is not invented.
    let r = row(ran(&[&[50.0]]), Side::NotRun("not run: memory".into()));
    assert_eq!(
        r.table_row(),
        "| Qwen3-0.6B | Q4_K_M | pp512@d0 | 50.0 | not run: memory | - | 1 |"
    );
    assert_eq!(r.to_json()["ratio"], Value::Null);
    assert_eq!(r.to_json()["llama_cpp"]["status"], "not run: memory");
}

fn opts<'a>(turns: &'a [String], depths: &'a [usize]) -> StandardOpts<'a> {
    StandardOpts {
        common: CompareOpts {
            dev: "Vulkan0",
            ngl: 99,
            threads: 0,
            reps: 1,
            ubatch: 0,
            llama_bench: "llama-bench",
            format: CompareFormat::Json,
            out_dir: None,
            host_label: None,
            llama_build_type: None,
        },
        depths,
        gen_tokens: 256,
        turns,
        json_out: None,
    }
}

/// A model that does not resolve, one whose file is missing and one that is no GGUF each
/// stay in the result as an entry with a status, in the table and in the JSON, never as an
/// error that ends the run.
#[test]
fn a_model_that_cannot_run_is_an_entry_not_a_missing_one() {
    let dir = std::env::temp_dir().join(format!("infr-compare-models-{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let junk = dir.join("junk-Q4_K_M.gguf");
    std::fs::write(&junk, b"not a gguf").unwrap();
    let missing = dir.join("missing-Q4_K_M.gguf");
    let (turns, depths) = (vec!["2048,256".to_string()], vec![16384usize]);
    let o = opts(&turns, &depths);
    let cfg = Arc::new(Config::default());

    // `ModelBench::new` fails only when a pull does; the status it makes is what is tested.
    let bad = ModelRun::unresolved(
        "org/rep|o:Q4",
        &anyhow::anyhow!("pull failed\nHTTP 404 | not found"),
    );
    let open = |path: &std::path::Path| {
        open_model(path.to_str().unwrap(), &o, &cfg, &[])
            .err()
            .expect("a model with no GGUF is not opened")
    };
    let unreadable = open(&junk);
    let gone = open(&missing);
    std::fs::remove_dir_all(&dir).ok();

    let bad_status = bad
        .status
        .clone()
        .expect("a model that does not resolve has a status");
    assert_eq!(bad_status, "error: pull failed/HTTP 404 / not found");
    assert_eq!(bad.name, "org/rep/o:Q4");
    let row = bad.status_row().unwrap();
    assert_eq!(
        row.matches('|').count(),
        8,
        "seven cells, whatever the error says: {row}"
    );
    assert!(
        row.contains(&format!("| {bad_status} | {bad_status} |")),
        "{row}"
    );

    for run in [&unreadable, &gone] {
        let status = run
            .status
            .as_deref()
            .expect("a model with no readable GGUF has a status");
        assert!(status.starts_with("not run: context unknown ("), "{status}");
        assert!(!status.contains('\n') && !status.contains('|'), "{status}");
        assert_eq!(run.quant, "Q4_K_M");
        assert!(run.rows.is_empty());
    }
    assert_eq!(unreadable.name, "junk");

    let run_info = start_standard_run_info(&o.common, test_probe());
    let json = standard_json(&run_info, &[bad, *unreadable, *gone]);
    let models = json["models"].as_array().unwrap();
    assert_eq!(models.len(), 3, "every model is in the object");
    assert_eq!(models[0]["status"], bad_status.as_str());
    assert!(
        models[1]["status"]
            .as_str()
            .unwrap()
            .starts_with("not run: context unknown")
    );
    assert_eq!(models[1]["cells"], json!([]));
    assert!(models[1]["n_ctx_train"].is_null());
    assert_eq!(json["run"]["mode"], "standard");
}

#[test]
fn a_model_that_did_run_has_status_ok_and_a_run_summary() {
    let run = ModelRun {
        name: "Qwen3-0.6B".into(),
        quant: "Q4_K_M".into(),
        n_ctx_train: Some(40960),
        prov: Provenance::default(),
        rows: vec![row(ran(&[&[1.0]]), ran(&[&[1.0]]))],
        status: None,
    };
    assert_eq!(run.to_json()["status"], "ok");
    assert_eq!(run.to_json()["cells"].as_array().unwrap().len(), 1);
    assert!(run.status_row().is_none());
    let o = opts(&[], &[]);
    let mut run_info = start_standard_run_info(&o.common, test_probe());
    run_info.close(true, None);
    let md_runs = run_info.render_md_runs(&[run.summary()]).join("\n");
    assert!(md_runs.contains("trained context 40960"), "{md_runs}");
}

/// Scripts standing in for the two tools, so the spawn, the parse and the row match run end to
/// end. Unix only: a script is how a stub prints exact bytes without another binary, and the
/// parsing they reach is covered on every platform by the tests above.
#[cfg(unix)]
pub(in crate::compare) mod stubs {
    use super::super::super::tests::bench_harness;
    use super::*;
    use std::os::unix::fs::PermissionsExt;
    use std::path::PathBuf;

    /// A directory with one executable `name` that runs `body` under `sh`.
    pub(in crate::compare) struct Stub {
        pub(in crate::compare) dir: PathBuf,
        pub(in crate::compare) exe: PathBuf,
    }

    impl Stub {
        pub(in crate::compare) fn new(body: &str) -> Self {
            static NEXT: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);
            let seq = NEXT.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
            let dir = std::env::temp_dir()
                .join(format!("infr-compare-stub-{}-{seq}", std::process::id()));
            std::fs::create_dir_all(&dir).unwrap();
            let exe = dir.join("stub");
            std::fs::write(&exe, format!("#!/bin/sh\n{body}\n")).unwrap();
            std::fs::set_permissions(&exe, std::fs::Permissions::from_mode(0o755)).unwrap();
            // Another test's `fork` can hold this file open for writing for a moment, which
            // makes its first `exec` fail with ETXTBSY: spend that here.
            for _ in 0..100 {
                match std::process::Command::new(&exe).output() {
                    Err(e) if e.kind() == std::io::ErrorKind::ExecutableFileBusy => {
                        std::thread::sleep(std::time::Duration::from_millis(20))
                    }
                    _ => break,
                }
            }
            Self { dir, exe }
        }

        /// A stub that prints `stdout` and exits 0.
        fn printing(stdout: &str) -> Self {
            Self::new(&format!("cat <<'EOF'\n{stdout}\nEOF"))
        }

        /// A stub that prints `stderr` and exits 1.
        fn failing(stderr: &str) -> Self {
            Self::new(&format!("cat >&2 <<'EOF'\n{stderr}\nEOF\nexit 1"))
        }
    }

    impl Drop for Stub {
        fn drop(&mut self) {
            std::fs::remove_dir_all(&self.dir).ok();
        }
    }

    #[test]
    fn a_stub_infr_gives_reps_and_placement() {
        let stub = Stub::printing(INFR_JSON);
        let mb = bench_harness(stub.exe.clone(), Vec::new());
        let mut prov = Provenance::default();
        let reps = mb
            .standard_infr(&Cell::pp(512, 0), 3, None, &mut prov)
            .unwrap();
        assert_eq!(rates(&reps), [1353.29, 1356.00, 1360.38]);
        let infr = prov.infr.unwrap();
        assert_eq!(infr["ubatch"], 512);
        assert_eq!(infr["kv_v"], "f16");
    }

    /// The real out-of-memory text, many lines with the phrase on the first, through the
    /// child's whole stderr: the path `infr_json` cut to its tail.
    #[test]
    fn a_stub_infr_that_cannot_fit_the_kv_is_memory() {
        let stub = Stub::failing(&no_kv_fits_stderr());
        let mb = bench_harness(stub.exe.clone(), Vec::new());
        let err = mb
            .standard_infr(&Cell::pp(4096, 16384), 3, None, &mut Provenance::default())
            .unwrap_err();
        assert_eq!(err, Failure::Memory);
    }

    #[test]
    fn a_stub_llama_bench_gives_the_matching_row_and_its_build() {
        let stub = Stub::printing(LLAMA_JSON);
        let mut mb = bench_harness("infr".into(), Vec::new());
        mb.llama_bench = stub.exe.to_string_lossy().into_owned();
        let mut prov = Provenance::default();
        let (reps, pause) = mb
            .standard_llama(&Cell::pg(2048, 256, 16384), 3, &mut prov)
            .unwrap();
        assert_eq!(pause, None, "the stub printed no progress");
        assert_eq!(rates(&reps), [1251.58, 1220.87, 1215.68]);
        let llama = prov.llama.unwrap();
        assert_eq!(llama["build_commit"], "d8c5a344f");
        assert_eq!(llama["build_number"], 7500);
        assert_eq!(llama["ubatch"], 512);
        assert_eq!(llama["type_k"], "f16");
    }

    #[test]
    fn a_stub_llama_bench_that_runs_out_of_memory_is_memory() {
        let stub = Stub::failing(
            "ggml_vulkan: vk::Device::allocateMemory: ErrorOutOfDeviceMemory\n\
             llama_bench: error: failed to create context with model 'x.gguf'",
        );
        let mut mb = bench_harness("infr".into(), Vec::new());
        mb.llama_bench = stub.exe.to_string_lossy().into_owned();
        let err = mb
            .standard_llama(&Cell::pp(512, 0), 3, &mut Provenance::default())
            .unwrap_err();
        assert_eq!(err, Failure::Memory);
    }

    /// A stub tool that notes each `-r` in `calls` and prints the reps that `-r` asks for: a
    /// first one half as fast, then warm ones of 2 ms.
    fn counting_tool(json: &str) -> Stub {
        Stub::new(&format!(
            r#"[ $# -eq 0 ] && exit 0
r=1
while [ $# -gt 0 ]; do [ "$1" = -r ] && r=$2; shift; done
echo "$r" >> "$(dirname "$0")/calls"
awk -v r="$r" 'function list(first, warm,   i, s) {{
  s = first; for (i = 1; i < r; i++) s = s ", " warm; return s }}
BEGIN {{ {json} }}'"#
        ))
    }

    fn calls(stub: &Stub) -> String {
        std::fs::read_to_string(stub.dir.join("calls")).unwrap()
    }

    #[test]
    fn both_tools_get_the_same_reps_and_drop_the_same_ones() {
        // 512 tokens at 256000 t/s is 2 ms.
        let infr =
            counting_tool(r#"printf "[{\"avg_ts\": 1, \"reps_ts\": [%s]}]", list(128000, 256000)"#);
        let llama = counting_tool(
            r#"printf "[{\"n_prompt\": 512, \"n_gen\": 0, \"avg_ts\": 1, ";
printf "\"samples_ts\": [%s], \"samples_ns\": [%s]}]", list(128000, 256000), list(4000000, 2000000)"#,
        );
        let mut mb = bench_harness(infr.exe.clone(), Vec::new());
        mb.llama_bench = llama.exe.to_string_lossy().into_owned();
        mb.reps = 3;
        let cell = Cell::pp(512, 0);
        let i = mb.infr(&cell, None).unwrap();
        let l = mb.llama(&cell).unwrap();
        assert_eq!(calls(&infr), "4\n1020\n");
        assert_eq!(calls(&llama), "4\n1020\n");
        for run in [i, l] {
            assert_eq!(run.figure(), Some(256_000.0));
            assert_eq!(run.first().unwrap().ts, 128_000.0);
            assert!(!run.short());
        }
    }

    /// At depth llama.cpp runs first, and infr's child gets its restore as the rep pause.
    #[test]
    fn at_depth_infr_s_reps_pause_as_long_as_llama_s_restore() {
        let infr = Stub::new(
            r#"[ $# -eq 0 ] && exit 0
echo "$*" >> "$(dirname "$0")/calls"
echo '[{"reps_ts": [1000, 1000]}]'"#,
        );
        let llama = Stub::new(
            r#"[ $# -eq 0 ] && exit 0
echo "$*" >> "$(dirname "$0")/calls"
for l in "depth run 1/2" "prompt run 1/2"; do echo "$l" >&2; done
sleep 0.3
for l in "depth run 2/2 (cached)" "prompt run 2/2"; do echo "$l" >&2; done
echo '[{"n_prompt": 4, "n_gen": 0, "samples_ts": [1000, 1000], "samples_ns": [1, 1]}]'"#,
        );
        let mut mb = bench_harness(infr.exe.clone(), Vec::new());
        mb.llama_bench = llama.exe.to_string_lossy().into_owned();
        let cell = Cell::pp(4, 4096);
        let mut pause_ms = None;
        let mut prov = Provenance::default();
        let o = opts(&[], &[]);
        let mut run_info = start_standard_run_info(&o.common, test_probe());
        let mut run =
            |tool| standard_run(&mb, &cell, 1, tool, &mut pause_ms, &mut prov, &mut run_info);
        let (i, l) = run_cell(mb.round_order(&cell), &mut run);
        let restored: f64 = l.pauses(true).split(", ").next().unwrap().parse().unwrap();
        // Well under the stub's sleep: a loaded machine can read the lines before it late.
        assert!((150.0..5000.0).contains(&restored), "{restored}");
        // Both of infr's rounds follow llama.cpp's first one.
        assert_eq!(i.pauses(true), format!("{restored:.1}, {restored:.1}"));
        let json = i.to_json()["rounds"][0]["rep_pause_ms"].as_f64().unwrap();
        assert!((json - restored).abs() < 0.1, "{json}");
        let args = calls(&infr);
        assert!(
            args.contains(&format!("--rep-pause-ms {restored:.1}")),
            "{args}"
        );
        assert!(calls(&llama).contains("--progress"));
        // At depth 0 nothing is read and nothing pauses.
        assert!(!mb.matches_restore(&Cell::pp(4, 0)));
        assert_eq!(mb.round_order(&Cell::pp(4, 0))[0], Tool::Infr);
        mb.ngl = 0;
        assert!(!mb.matches_restore(&cell));
        mb.ngl = 99;
        for dev in ["metal", "cpu"] {
            mb.dev = dev.into();
            assert!(!mb.matches_restore(&cell), "{dev}");
        }
    }

    /// The pair `infr compare` and `--sweep` measure: llama.cpp first at depth, its restore
    /// handed to infr, and the old order without a pause at depth 0.
    #[test]
    fn both_tools_run_in_the_order_the_pause_needs() {
        let log = std::env::temp_dir().join(format!("infr-compare-order-{}", std::process::id()));
        let infr = Stub::new(&format!(
            r#"[ $# -eq 0 ] && exit 0
echo "infr $*" >> "{}"
echo '[{{"reps_ts": [1, 1]}}]'"#,
            log.display()
        ));
        let llama = Stub::new(&format!(
            r#"[ $# -eq 0 ] && exit 0
echo "llama $*" >> "{}"
case "$*" in *"-d 4096"*) ns=1 ;; *) ns=2000000000 ;; esac
for l in "depth run 1/2" "prompt run 1/2"; do echo "$l" >&2; done
sleep 0.3
for l in "depth run 2/2 (cached)" "prompt run 2/2"; do echo "$l" >&2; done
echo "[{{\"n_prompt\": 4, \"n_gen\": 0, \"samples_ts\": [1, 1], \"samples_ns\": [$ns, $ns]}}]""#,
            log.display()
        ));
        let mut mb = bench_harness(infr.exe.clone(), Vec::new());
        mb.llama_bench = llama.exe.to_string_lossy().into_owned();
        let measured = |cell| {
            std::fs::remove_file(&log).ok();
            let (infr, llama) = mb.measure_both(&cell, None);
            let order = std::fs::read_to_string(&log).unwrap();
            (infr.unwrap(), llama.unwrap(), order)
        };
        let (i, l, order) = measured(Cell::pp(4, 4096));
        let ms = l.pause_ms().unwrap();
        assert!(ms >= 150.0, "{ms}");
        assert_eq!(i.pause_ms(), Some(ms));
        assert!(order.starts_with("llama "), "{order}");
        assert!(
            order.contains(&format!("--rep-pause-ms {ms:.1}")),
            "{order}"
        );
        let (i, l, order) = measured(Cell::pp(4, 0));
        assert_eq!((i.pause_ms(), l.pause_ms()), (None, None));
        assert!(order.starts_with("infr "), "{order}");
        assert!(!order.contains("--rep-pause-ms"), "{order}");
        std::fs::remove_file(&log).ok();
    }

    #[test]
    fn a_tool_that_returns_fewer_reps_than_asked_has_no_figure() {
        let one = r#"printf "[{\"avg_ts\": 9, \"reps_ts\": [9]}]""#;
        let infr = counting_tool(one);
        let llama = Stub::printing(
            r#"[{"n_prompt": 512, "n_gen": 0, "avg_ts": 9, "samples_ts": [9], "samples_ns": [1]}]"#,
        );
        let mut mb = bench_harness(infr.exe.clone(), Vec::new());
        mb.llama_bench = llama.exe.to_string_lossy().into_owned();
        let cell = Cell::pp(512, 0);
        let err = mb.infr(&cell, None).unwrap_err().to_string();
        assert_eq!(err, "infr bench: 1 reps in reps_ts, expected 2");
        let log = crate::test_log::logged(|| assert!(mb.llama(&cell).is_none()));
        assert!(log.contains("1 reps in samples_ts, expected 2"), "{log}");
    }
}

#[test]
fn the_depth_note_goes_with_a_cell_at_depth() {
    let run = |at_depth| {
        let mut r = row(ran(&[&[1.0]]), ran(&[&[1.0]]));
        r.at_depth = at_depth;
        ModelRun {
            name: "m".into(),
            quant: "q".into(),
            n_ctx_train: None,
            prov: Provenance::default(),
            rows: vec![r],
            status: None,
        }
    };
    let o = opts(&[], &[]);
    let mut ri = start_standard_run_info(&o.common, test_probe());
    ri.close(true, note_at_depth(&[run(false)], &o.common));
    assert_eq!(
        standard_json(&ri, &[run(false)])["run"]["settings"]["depth_note"],
        Value::Null
    );
    ri.close(true, note_at_depth(&[run(true)], &o.common));
    assert_eq!(
        standard_json(&ri, &[run(true)])["run"]["settings"]["depth_note"],
        DEPTH_NOTE
    );
    // Where no restore is read, the note says that infr did not pause.
    let mut metal = opts(&[], &[]);
    metal.common.dev = "metal";
    let mut ri_metal = start_standard_run_info(&metal.common, test_probe());
    ri_metal.close(true, note_at_depth(&[run(true)], &metal.common));
    assert_eq!(
        standard_json(&ri_metal, &[run(true)])["run"]["settings"]["depth_note"],
        DEPTH_NOTE_UNMATCHED
    );
}

/// A restore that was to be matched and was not read says so in the details.
#[test]
fn an_unread_restore_is_said_in_the_details() {
    let mut r = row(ran(&[&[1.0]]), ran(&[&[1.0]]));
    assert!(
        r.detail_row().contains("| - | - | 0.50 |"),
        "{}",
        r.detail_row()
    );
    r.matched = true;
    assert!(
        r.detail_row().contains("| not read | not read | 0.50 |"),
        "{}",
        r.detail_row()
    );
}

/// Two rounds of unequal length weigh alike: the mean of their means, not of their reps.
#[test]
fn a_long_round_weighs_no_more_than_a_short_one() {
    let side = ran(&[&[100.0], &[200.0, 200.0, 200.0]]);
    assert_eq!(side.avg(), Some(150.0));
    assert_eq!(side.text(), "150");
}

#[test]
fn a_short_side_says_so_in_its_json() {
    let cell = Cell::pp(2, 0);
    let reps = vec![
        Rep {
            ts: 1.0,
            secs: 1e-4
        };
        MAX_RUN_REPS
    ];
    let side = Side::Ran(vec![Run::new(&cell, reps, 1)]);
    assert_eq!(side.to_json()["short"], true);
    assert_eq!(side.to_json()["rounds"][0]["short"], true);
    assert_eq!(ran(&[&[1.0]]).to_json()["short"], false);
}

#[test]
fn each_tool_s_first_rep_is_in_its_own_column() {
    let side = |first: f64| {
        let reps = [first, 50.0].map(|ts| Rep { ts, secs: 2.0 }).to_vec();
        Side::Ran(vec![Run::new(&Cell::pp(512, 0), reps, 1)])
    };
    assert_eq!(
        row(side(7.0), side(9.0)).detail_row(),
        "| Qwen3-0.6B | pp512@d0 | 50.0-50.0 | 50.0-50.0 | 7.0 | 9.0 | - | - | 0.50 |"
    );
}

#[test]
fn a_row_knows_whether_its_cell_is_at_depth() {
    let run = ModelRun::failed("m".into(), "q".into(), None, "x".into());
    let none = || Side::NotRun("x".into());
    let at = |cell: Cell| {
        CellRow::new(&run.name, &run.quant, &cell, false, None, none(), none()).at_depth
    };
    assert!(at(Cell::pp(4, 4096)));
    assert!(!at(Cell::pp(4096, 0)));
}

/// The arm order says that llama.cpp goes first at depth only where it does.
#[test]
fn the_header_gives_the_order_the_cells_run_in() {
    let on = |dev, ngl| standard_arm_order(dev, ngl);
    assert_eq!(on("Vulkan0", 99), "ABBA (llama.cpp first at depth)");
    for other in [on("metal", 99), on("Vulkan0", 0)] {
        assert_eq!(other, "ABBA");
    }
}

#[test]
fn a_cell_with_slow_reps_has_marked_figures_and_no_ratio() {
    let steady = || ran(&[&[871.0, 871.0, 871.0]]);
    let bad = || ran(&[&[88.0, 101.0, 9.0]]);
    let r = row(steady(), bad());
    assert_eq!(
        r.table_row(),
        "| Qwen3-0.6B | Q4_K_M | pp512@d0 | 871 | 66.0\u{a7} | not comparable: slow reps \
         (llama.cpp) | 1 |"
    );
    let json = r.to_json();
    assert_eq!(json["ratio"], Value::Null);
    assert_eq!(json["not_comparable"], json!(["llama_cpp"]));
    assert_eq!(json["llama_cpp"]["rounds"][0]["fastest_t_s"], 101.0);
    assert!(
        r.detail_row()
            .contains("| 871-871 | 9.0-101 (fastest 101) |"),
        "{}",
        r.detail_row()
    );
    assert_eq!(json["llama_cpp"]["slow_reps"], true);
    assert_eq!(json["infr"]["slow_reps"], false);
    assert_eq!(json["llama_cpp"]["avg"], 66.0);
    // The reps themselves are as they were.
    assert_eq!(json["llama_cpp"]["rounds"][0]["reps"][3]["counted"], true);

    let both = row(bad(), bad());
    assert!(
        both.table_row()
            .ends_with("slow reps (infr, llama.cpp) | 1 |"),
        "{}",
        both.table_row()
    );
    assert_eq!(
        both.to_json()["not_comparable"],
        json!(["infr", "llama_cpp"])
    );
    assert_eq!(
        row(steady(), steady()).to_json()["not_comparable"],
        json!([])
    );

    let Side::Ran(rounds) = bad() else {
        unreachable!()
    };
    let partial = row(Side::Partial(rounds, "memory".into()), steady());
    assert_eq!(
        partial.table_row(),
        "| Qwen3-0.6B | Q4_K_M | pp512@d0 | 66.0\u{a7} (partial: memory) | 871 | not \
         comparable: slow reps (infr) | 1 |"
    );
    let alone = row(bad(), Side::NotRun("not run: memory".into()));
    assert_eq!(
        alone.table_row(),
        "| Qwen3-0.6B | Q4_K_M | pp512@d0 | 66.0\u{a7} | not run: memory | not comparable: slow \
         reps (infr) | 1 |"
    );
    assert_eq!(alone.to_json()["ratio"], Value::Null);
    let ri = start_standard_run_info(&opts(&[], &[]).common, test_probe());
    assert_eq!(
        standard_json(&ri, &[])["run"]["settings"]["slow_rep_share"],
        super::super::reps::SLOW_REP_SHARE
    );
}
