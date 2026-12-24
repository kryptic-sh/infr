use super::*;

fn ran(rounds: &[&[f64]]) -> Side {
    Side::Ran(rounds.iter().map(|r| r.to_vec()).collect())
}

#[test]
fn a_cell_runs_infr_llama_llama_infr() {
    let mut order = Vec::new();
    let (infr, llama) = run_cell(|tool| {
        order.push(tool);
        Ok(vec![order.len() as f64])
    });
    assert_eq!(order, [Tool::Infr, Tool::Llama, Tool::Llama, Tool::Infr]);
    // infr ran 1st and 4th, llama.cpp 2nd and 3rd.
    assert_eq!(infr, ran(&[&[1.0], &[4.0]]));
    assert_eq!(llama, ran(&[&[2.0], &[3.0]]));
}

#[test]
fn a_failing_tool_is_recorded_and_the_other_still_runs() {
    let mut calls = Vec::new();
    let (infr, llama) = run_cell(|tool| {
        calls.push(tool);
        match tool {
            Tool::Infr => Err(Failure::Memory),
            Tool::Llama => Ok(vec![10.0, 20.0]),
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
    let (infr, llama) = run_cell(|tool| match tool {
        Tool::Llama => Ok(vec![50.0]),
        Tool::Infr => {
            infr_runs += 1;
            if infr_runs == 1 {
                Ok(vec![100.0, 102.0])
            } else {
                Err(Failure::Memory)
            }
        }
    });
    assert_eq!(
        infr,
        Side::Partial(vec![vec![100.0, 102.0]], "memory".into())
    );
    assert_eq!(llama, ran(&[&[50.0], &[50.0]]));
    let row = CellRow {
        model: "m".into(),
        quant: "q".into(),
        shape: "pp512@d0".into(),
        load: None,
        infr,
        llama,
    };
    // The figure from the round that ran is shown, labelled, and no ratio is drawn from half
    // the rounds.
    assert_eq!(
        row.table_row(),
        "| m | q | pp512@d0 | 101 (partial: memory) | 50.0 | - |"
    );
    assert_eq!(row.to_json()["infr"]["status"], "partial");
    assert_eq!(row.to_json()["infr"]["failure"], "memory");
    assert_eq!(row.to_json()["ratio"], Value::Null);
}

#[test]
fn a_partial_figure_names_its_cause_without_repeating_not_run() {
    let rounds = vec![vec![100.0, 102.0]];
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
fn the_figure_is_the_mean_of_every_rep_and_keeps_full_precision() {
    let side = ran(&[&[100.0, 101.0, 102.0], &[103.0, 104.0, 105.5]]);
    assert_eq!(side.avg(), Some(615.5 / 6.0));
    assert_eq!(side.text(), "103");
    assert_eq!(side.spread(), "100-106");
    assert_eq!(side.to_json()["avg"], json!(615.5 / 6.0));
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
{"build_commit": "d8c5a344f", "build_number": 7500, "cpu_info": "cpu", "gpu_info": "NVIDIA GeForce MX550", "backends": "Vulkan", "model_filename": "m.gguf", "model_type": "qwen3 0.6B Q4_K - Medium", "model_size": 396705792, "model_n_params": 596049920, "n_batch": 2048, "n_ubatch": 512, "n_threads": 8, "type_k": "f16", "type_v": "f16", "n_gpu_layers": 999, "flash_attn": -1, "n_prompt": 512, "n_gen": 0, "n_depth": 0, "test_time": "2026-12-15T00:00:00Z", "avg_ns": 1, "stddev_ns": 1, "avg_ts": 9999.0, "stddev_ts": 1.0, "samples_ts": [9999.0, 9999.0, 9999.0]},
{"build_commit": "d8c5a344f", "build_number": 7500, "cpu_info": "cpu", "gpu_info": "NVIDIA GeForce MX550", "backends": "Vulkan", "model_filename": "m.gguf", "model_type": "qwen3 0.6B Q4_K - Medium", "model_size": 396705792, "model_n_params": 596049920, "n_batch": 2048, "n_ubatch": 512, "n_threads": 8, "type_k": "f16", "type_v": "f16", "n_gpu_layers": 999, "flash_attn": -1, "n_prompt": 2048, "n_gen": 256, "n_depth": 16384, "test_time": "2026-12-15T00:00:00Z", "avg_ns": 1, "stddev_ns": 1, "avg_ts": 1229.374319, "stddev_ts": 15.2, "samples_ts": [1251.58, 1220.87, 1215.68]}
]"#;

#[test]
fn an_infr_bench_row_gives_its_reps_and_placement() {
    let (reps, row) = parse_infr_output(true, INFR_JSON.as_bytes(), "").unwrap();
    assert_eq!(reps, [1353.29, 1356.00, 1360.38]);
    assert_eq!(row["ubatch"], 512);
    assert_eq!(row["kv_k"], "f16");
    assert_eq!(
        parse_infr_output(false, b"", &no_kv_fits_stderr()).unwrap_err(),
        Failure::Memory,
        "a failed child is classified from its whole stderr"
    );
    assert!(matches!(
        parse_infr_output(true, b"not json", ""),
        Err(Failure::Error(_))
    ));
    assert!(matches!(
        parse_infr_output(true, br#"[{"avg_ts": 1.0}]"#, ""),
        Err(Failure::Error(_))
    ));
}

#[test]
fn a_llama_bench_row_is_picked_by_its_shape_and_gives_its_samples() {
    let cell = Cell::pg(2048, 256, 16384);
    let (reps, row) = parse_llama_output(&cell, LLAMA_JSON.as_bytes(), "").unwrap();
    assert_eq!(reps, [1251.58, 1220.87, 1215.68]);
    assert_eq!(row["build_commit"], "d8c5a344f");
    assert_eq!(row["n_ubatch"], 512);
    // A shape the run printed no row for.
    assert!(matches!(
        parse_llama_output(&Cell::tg(128, 0), LLAMA_JSON.as_bytes(), ""),
        Err(Failure::Error(_))
    ));
    // No JSON at all: the cause is on stderr.
    assert_eq!(
        parse_llama_output(
            &cell,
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
        load: Some(0.5),
        infr,
        llama,
    }
}

#[test]
fn a_table_row_has_the_plan_s_six_columns() {
    let r = row(ran(&[&[2764.0]]), ran(&[&[2649.0]]));
    assert_eq!(
        r.table_row(),
        "| Qwen3-0.6B | Q4_K_M | pp512@d0 | 2764 | 2649 | 1.043 |"
    );
    assert_eq!(
        TABLE_HEADER.lines().next().unwrap().matches('|').count(),
        7,
        "six columns"
    );
    assert_eq!(
        r.detail_row(),
        "| Qwen3-0.6B | pp512@d0 | 2764-2764 | 2649-2649 | 0.50 |"
    );
}

#[test]
fn a_cell_that_did_not_run_stays_in_the_table() {
    let none = || Side::NotRun("not run: context".into());
    assert_eq!(
        row(none(), none()).table_row(),
        "| Qwen3-0.6B | Q4_K_M | pp512@d0 | not run: context | not run: context | - |"
    );
    // One tool's figure is kept, the ratio is not invented.
    let r = row(ran(&[&[50.0]]), Side::NotRun("not run: memory".into()));
    assert_eq!(
        r.table_row(),
        "| Qwen3-0.6B | Q4_K_M | pp512@d0 | 50.0 | not run: memory | - |"
    );
    assert_eq!(r.to_json()["ratio"], Value::Null);
    assert_eq!(r.to_json()["llama_cpp"]["status"], "not run: memory");
}

fn opts<'a>(turns: &'a [String], depths: &'a [usize]) -> StandardOpts<'a> {
    StandardOpts {
        depths,
        gen_tokens: 256,
        turns,
        dev: "Vulkan0",
        ngl: 99,
        threads: 0,
        reps: 1,
        ubatch: 0,
        llama_bench: "llama-bench",
        json: true,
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
    let cells = standard_cells(&depths, 256, &[(2048, 256)]);

    // `ModelBench::new` fails only when a pull does; the status it makes is what is tested.
    let bad = ModelRun::unresolved(
        "org/rep|o:Q4",
        &anyhow::anyhow!("pull failed\nHTTP 404 | not found"),
    );
    let unreadable = run_model(junk.to_str().unwrap(), &o, &cells, &cfg, &[]);
    let gone = run_model(missing.to_str().unwrap(), &o, &cells, &cfg, &[]);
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
        7,
        "six cells, whatever the error says: {row}"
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

    let json = standard_json(&o, &[bad, unreadable, gone]);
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
}

#[test]
fn a_model_that_did_run_has_status_ok_and_a_footer() {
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
    assert!(
        run.footer().contains("trained context 40960"),
        "{}",
        run.footer()
    );
}

/// Scripts standing in for the two tools, so the spawn, the parse and the row match run end to
/// end. Unix only: a script is how a stub prints exact bytes without another binary, and the
/// parsing they reach is covered on every platform by the tests above.
#[cfg(unix)]
mod stubs {
    use super::super::super::tests::bench_harness;
    use super::*;
    use std::os::unix::fs::PermissionsExt;
    use std::path::PathBuf;

    /// A directory with one executable `name` that runs `body` under `sh`.
    struct Stub {
        dir: PathBuf,
        exe: PathBuf,
    }

    impl Stub {
        fn new(body: &str) -> Self {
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
        let reps = mb.standard_infr(&Cell::pp(512, 0), &mut prov).unwrap();
        assert_eq!(reps, [1353.29, 1356.00, 1360.38]);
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
            .standard_infr(&Cell::pp(4096, 16384), &mut Provenance::default())
            .unwrap_err();
        assert_eq!(err, Failure::Memory);
    }

    #[test]
    fn a_stub_llama_bench_gives_the_matching_row_and_its_build() {
        let stub = Stub::printing(LLAMA_JSON);
        let mut mb = bench_harness("infr".into(), Vec::new());
        mb.llama_bench = stub.exe.to_string_lossy().into_owned();
        let mut prov = Provenance::default();
        let reps = mb
            .standard_llama(&Cell::pg(2048, 256, 16384), &mut prov)
            .unwrap();
        assert_eq!(reps, [1251.58, 1220.87, 1215.68]);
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
            .standard_llama(&Cell::pp(512, 0), &mut Provenance::default())
            .unwrap_err();
        assert_eq!(err, Failure::Memory);
    }
}
