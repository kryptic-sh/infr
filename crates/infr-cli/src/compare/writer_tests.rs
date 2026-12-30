use super::*;
use crate::compare::cells::{Cell, Tool};
use crate::compare::compare_infr_dev;
use crate::compare::record::{
    CompareMode, RunHost, RunInfo, RunProbe, redact_command, redact_home_path, redact_model_arg,
    redact_set_overrides,
};
use crate::compare::reps::Rep;
use crate::compare::runner::{BenchRunner, DgInfrMeasure, Failure};
use crate::compare::standard::tests::TestDir;
use crate::compare::standard::{StandardOpts, run_models, start_standard_run_info};
use crate::compare::stop::Stop;
use crate::compare::sweep::{run_sweep_with, sweep_arm_order};
use crate::compare::{CompareOpts, ModelBench, run_single_with};
use infr_core::config::Config;
use infr_testkit::gguf::{Meta, SyntheticModel, TempGguf};
use serde_json::json;
use std::cell::RefCell;
use std::collections::BTreeMap;
use std::sync::Arc;

#[test]
fn device_name_sanitizes_to_letters_digits_dash_and_underscore() {
    assert_eq!(
        sanitize_device_name("AMD Radeon RX 7900 XTX (RADV NAVI31)"),
        "AMD-Radeon-RX-7900-XTX-RADV-NAVI31"
    );
    assert_eq!(sanitize_device_name("Vulkan0"), "Vulkan0");
    assert_eq!(sanitize_device_name("my_gpu:0/1"), "my_gpu-0-1");
    assert_eq!(sanitize_device_name("///"), "device");
}

#[test]
fn partial_file_retries_collisions_and_keeps_partial_when_commit_fails() {
    let dir = TestDir::new("partial-file");
    let existing1 = dir.path().join("run.md");
    let existing2 = dir.path().join("run-2.md");
    std::fs::write(&existing1, b"first").unwrap();
    std::fs::write(&existing2, b"second").unwrap();

    let p = PartialFile::create(dir.path(), "20261230T010203Z").unwrap();
    let dest = p
        .commit_bytes_with(
            "run",
            "md",
            b"third",
            infr_plat::persist::commit_file_noreplace,
        )
        .unwrap();
    assert_eq!(dest, dir.path().join("run-3.md"));
    assert_eq!(std::fs::read(&dest).unwrap(), b"third");
    assert_eq!(std::fs::read(&existing1).unwrap(), b"first");
    assert_eq!(std::fs::read(&existing2).unwrap(), b"second");

    // When every no-replace mechanism refuses, fail loudly and keep `.partial` on disk.
    let p2 = PartialFile::create(dir.path(), "20261230T010204Z").unwrap();
    let partial_path = p2.path().to_path_buf();
    let err = p2
        .commit_bytes_with("run", "md", b"keep-partial", |_, _| {
            Err(io::Error::new(io::ErrorKind::Unsupported, "refused"))
        })
        .unwrap_err();
    assert!(
        format!("{err:#}").contains("temporary file kept"),
        "{err:#}"
    );
    assert_eq!(std::fs::read(&partial_path).unwrap(), b"keep-partial");
}

/// A synthetic GGUF with `llama.context_length = 128` for testing `ModelBench::new` and
/// `trained_context` without spawning external tools.
fn synthetic_qwen_gguf(tag: &str) -> TempGguf {
    TempGguf::write(
        tag,
        &SyntheticModel {
            meta: vec![
                ("general.architecture".into(), Meta::Str("llama".into())),
                ("llama.context_length".into(), Meta::U32(128)),
                ("llama.block_count".into(), Meta::U32(1)),
                ("llama.embedding_length".into(), Meta::U32(64)),
                ("llama.feed_forward_length".into(), Meta::U32(128)),
                ("llama.attention.head_count".into(), Meta::U32(2)),
                ("llama.attention.head_count_kv".into(), Meta::U32(2)),
            ],
            tensors: Vec::new(),
        },
    )
}

/// In-memory [`BenchRunner`] stub that returns realistic `infr bench --json` and `llama-bench`
/// rows without spawning child processes.
struct StubRunner {
    stop: Stop,
    fail_cells: RefCell<Vec<String>>,
    is_dg: bool,
    has_mtp: bool,
    stop_after_calls: Option<usize>,
    calls: RefCell<usize>,
    stopped_flag: Arc<std::sync::atomic::AtomicBool>,
}

impl StubRunner {
    fn new(stopped_flag: Arc<std::sync::atomic::AtomicBool>) -> Self {
        let f = Arc::clone(&stopped_flag);
        Self {
            stop: Stop::when(move || f.load(std::sync::atomic::Ordering::Relaxed)),
            fail_cells: RefCell::new(Vec::new()),
            is_dg: false,
            has_mtp: false,
            stop_after_calls: None,
            calls: RefCell::new(0),
            stopped_flag,
        }
    }

    fn tick(&self) {
        let mut c = self.calls.borrow_mut();
        *c += 1;
        if let Some(limit) = self.stop_after_calls
            && *c >= limit
        {
            self.stopped_flag
                .store(true, std::sync::atomic::Ordering::Relaxed);
        }
    }
}

impl BenchRunner for StubRunner {
    fn is_dg(&self) -> bool {
        self.is_dg
    }

    fn has_mtp_head(&self) -> bool {
        self.has_mtp
    }

    fn matches_restore(&self, cell: &Cell) -> bool {
        cell.depth > 0
    }

    fn round_order(&self, cell: &Cell) -> [Tool; 4] {
        if self.matches_restore(cell) {
            [Tool::Llama, Tool::Infr, Tool::Infr, Tool::Llama]
        } else {
            [Tool::Infr, Tool::Llama, Tool::Llama, Tool::Infr]
        }
    }

    fn stop(&self) -> &Stop {
        &self.stop
    }

    fn set_stop(&mut self, stop: Stop) {
        self.stop = stop;
    }

    fn run_infr(
        &self,
        cell: &Cell,
        reps: usize,
        _pause_ms: Option<f64>,
    ) -> Result<(Vec<Rep>, Value), Failure> {
        self.tick();
        if self.fail_cells.borrow().contains(&cell.label()) {
            return Err(Failure::Error("synthetic infr failure".into()));
        }
        let r: Vec<Rep> = (0..reps)
            .map(|_| Rep {
                ts: 250.0,
                secs: 2.0,
            })
            .collect();
        let row = json!({
            "avg_ts": 250.0,
            "reps_ts": vec![250.0; reps],
            "workload": "llama-bench",
            "ubatch": 512,
            "ubatch_pinned": false,
            "kv_k": "f16",
            "kv_v": "f16",
            "device": {
                "index": 0,
                "name": "AMD Radeon RX 7900 XTX",
                "vendor": "amd",
                "backend": "Vulkan",
                "driver_name": "MESA_RADV",
                "driver_version": "0x6803003",
            }
        });
        Ok((r, row))
    }

    fn run_llama(
        &self,
        cell: &Cell,
        reps: usize,
    ) -> Result<(Vec<Rep>, Value, Option<f64>), Failure> {
        self.tick();
        let r: Vec<Rep> = (0..reps)
            .map(|_| Rep {
                ts: 200.0,
                secs: 2.0,
            })
            .collect();
        let row = json!({
            "build_commit": "89a6a470",
            "build_number": 12940,
            "n_ubatch": 512,
            "type_k": "f16",
            "type_v": "f16",
            "gpu_info": "AMD Radeon RX 7900 XTX",
            "backends": "Vulkan",
            "cpu_info": "AMD Ryzen 9 9950X3D",
        });
        let pause = (cell.depth > 0).then_some(21.5);
        Ok((r, row, pause))
    }

    fn run_infr_mtp(&self, _n_gen: usize) -> anyhow::Result<f64> {
        Ok(350.0)
    }

    fn run_llama_mtp(&self, _n_gen: usize) -> Option<f64> {
        Some(260.0)
    }

    fn run_dg_infr(&self, _n_gen: usize) -> anyhow::Result<DgInfrMeasure> {
        Ok(DgInfrMeasure {
            gen_ts: 42.0,
            parallel_ts: 180.0,
            steps: 20.0,
            setup_secs: 1.25,
            device: None,
        })
    }

    fn run_dg_llama(&self, _n_gen: usize) -> Option<crate::compare::diffusion::DgLlamaResult> {
        Some(crate::compare::diffusion::DgLlamaResult {
            e2e_ts: 35.0,
            step_ts: 150.0,
            steps: 24.0,
        })
    }
}

fn redacted_probe(home: &Path, gguf_path: &Path) -> RunProbe {
    let raw_cmd = vec![
        home.join("bin/infr").to_string_lossy().into_owned(),
        "compare".into(),
        gguf_path.to_string_lossy().into_owned(),
        "--standard".into(),
        "--set".into(),
        "serve.api_keys=top-secret-key".into(),
        "--config".into(),
        home.join("bench.toml").to_string_lossy().into_owned(),
        "--llama-bench".into(),
        home.join("llama.cpp/llama-bench")
            .to_string_lossy()
            .into_owned(),
    ];
    RunProbe {
        start_utc: "20261230T081500Z".into(),
        start_load: Some(0.42),
        command: redact_command(&raw_cmd, Some(home)),
        host: RunHost {
            os: Some("Linux 7.3.10".into()),
            cpu: Some("AMD Ryzen 9 9950X3D".into()),
            ram_bytes: Some(64 * 1024 * 1024 * 1024),
            label: Some("xtx-box".into()),
        },
        fork: Some("https://github.com/ggml-org/llama.cpp".into()),
        checkout_commit: Some("89a6a4701".into()),
        gatr_perf_what: Some("unit test lock".into()),
        config_file: Some(redact_home_path(
            &home.join("bench.toml").to_string_lossy(),
            Some(home),
        )),
        tuning_hash: Some("0123abcd".into()),
        tuning_match_key: Some("vendor=amd arch=rdna3".into()),
        set_overrides: redact_set_overrides(&["serve.api_keys=top-secret-key".into()], Some(home)),
        infr_tune: vec!["gemv_sg.rows=4".into()],
        utc_reader: || "20261230T081600Z".into(),
        load_reader: || Some(0.51),
    }
}

/// Parse the device-page pasteable Markdown block: verifies the 7-column summary table and
/// `### Runs` section exist, and returns parsed rows `(model, quant, shape, infr, llama, ratio, run)`.
fn parse_device_page_md(md: &str) -> (Vec<[String; 7]>, BTreeMap<String, String>) {
    let lines: Vec<&str> = md.lines().collect();
    let hdr_idx = lines
        .iter()
        .position(|l| {
            *l == "| Model | Quant | Shape | infr t/s | llama.cpp t/s | infr/llama | Run |"
        })
        .expect("missing device-page table header");
    assert_eq!(
        lines.get(hdr_idx + 1).copied(),
        Some("| --- | --- | --- | ---: | ---: | ---: | --- |")
    );
    let mut rows = Vec::new();
    for line in &lines[hdr_idx + 2..] {
        if !line.starts_with("| ") {
            break;
        }
        let cols: Vec<String> = line
            .trim_matches('|')
            .split('|')
            .map(|c| c.trim().to_string())
            .collect();
        assert_eq!(cols.len(), 7, "expected 7 columns in `{line}`");
        rows.push(cols.try_into().unwrap());
    }
    assert!(!rows.is_empty(), "device table had no rows");

    let runs_idx = lines
        .iter()
        .position(|l| *l == "### Runs")
        .expect("missing ### Runs section");
    let run_header = lines[runs_idx + 1..]
        .iter()
        .find(|l| !l.is_empty())
        .expect("missing Run 1 bullet");
    assert!(run_header.starts_with("- **Run 1 — "), "{run_header}");

    let mut bullets = BTreeMap::new();
    for line in lines[runs_idx + 1..].iter() {
        if let Some(rest) = line.strip_prefix("  - ")
            && let Some((k, v)) = rest.split_once(':')
        {
            bullets.insert(k.trim().to_string(), v.trim().to_string());
        }
    }
    for required in [
        "infr",
        "llama.cpp",
        "Device",
        "Host",
        "Command",
        "Arm order",
        "Settings",
        "gatr perf",
        "Load",
    ] {
        assert!(
            bullets.contains_key(required),
            "missing `{required}` bullet in ### Runs:\n{md}"
        );
    }
    (rows, bullets)
}

/// Drives all 3 modes (`--standard`, `--sweep`, single-model) through `SyntheticModel` +
/// `ModelBench::new` + stub `BenchRunner` (no child processes spawned), checking both `md` and
/// `json` formats, redaction, `--out-dir` byte identity, and `error:`/`not run:` persistence.
#[test]
fn all_three_modes_emit_self_describing_md_and_json_via_synthetic_model() {
    let gguf = synthetic_qwen_gguf("sdr-all-modes");
    let home = gguf.path().parent().unwrap().to_path_buf();
    let cfg = Arc::new(Config::default());
    let model_str = gguf.path().to_str().unwrap().to_string();
    let mb = ModelBench::new(
        &model_str,
        "Vulkan0",
        99,
        0,
        1,
        0,
        "llama-bench",
        cfg.clone(),
        &[],
    )
    .expect("ModelBench::new resolves SyntheticModel");
    assert_eq!(compare_infr_dev("MTL0"), "metal");
    let trained = infr_llama::trained_context(&mb.gguf_path).expect("trained_context");
    assert_eq!(trained, 128);

    // 1. `--standard` in MD and JSON (with one error cell and one context-refused cell).
    for fmt in [CompareFormat::Md, CompareFormat::Json] {
        let out_dir = TestDir::new("std-run");
        let turns = vec!["16,8".to_string()];
        let depths = vec![64usize];
        let opts = StandardOpts {
            common: CompareOpts {
                dev: "Vulkan0",
                ngl: 99,
                threads: 0,
                reps: 1,
                ubatch: 0,
                llama_bench: "llama-bench",
                format: fmt,
                out_dir: Some(out_dir.path()),
                host_label: Some("xtx-box"),
                llama_build_type: Some("Release"),
            },
            depths: &depths,
            gen_tokens: 16,
            turns: &turns,
            json_out: None,
        };
        let mut run_info =
            start_standard_run_info(&opts.common, redacted_probe(&home, gguf.path()));
        let writer =
            CompareWriter::buffered(fmt, Some(out_dir.path()), &run_info.start_utc).unwrap();
        let cells = vec![Cell::pp(16, 0), Cell::pp(8, 64), Cell::pp(256, 0)];
        let stopped_flag = Arc::new(std::sync::atomic::AtomicBool::new(false));
        let stop = Stop::when(|| false);
        run_models(
            std::slice::from_ref(&model_str),
            &opts,
            &cells,
            &stop,
            &mut run_info,
            writer,
            |_| {
                let runner = StubRunner::new(Arc::clone(&stopped_flag));
                runner.fail_cells.borrow_mut().push("pp16@d0".into());
                let (name, quant) = crate::compare::model_name_quant(&model_str, &mb.gguf_path);
                let run = crate::compare::standard::ModelRun {
                    name,
                    quant,
                    n_ctx_train: Some(trained),
                    prov: Default::default(),
                    rows: Vec::new(),
                    status: None,
                };
                Ok((runner, run))
            },
        )
        .unwrap();

        let files: Vec<_> = std::fs::read_dir(out_dir.path())
            .unwrap()
            .map(|e| e.unwrap().path())
            .collect();
        assert_eq!(files.len(), 1, "completed run with error row writes file");
        let fname = files[0].file_name().unwrap().to_str().unwrap();
        let ext = if fmt == CompareFormat::Md {
            "md"
        } else {
            "json"
        };
        assert!(
            fname.starts_with("20261230T081500Z-")
                && fname.ends_with(&format!("-AMD-Radeon-RX-7900-XTX.{ext}")),
            "{fname}"
        );
        let content = std::fs::read_to_string(&files[0]).unwrap();
        assert!(!content.contains("top-secret-key"), "{content}");
        assert!(
            !content.contains(&home.to_string_lossy().to_string()),
            "home path leaked: {content}"
        );
        assert!(content.contains("serve.api_keys"));
        assert!(content.contains(&redact_model_arg(&model_str, Some(&home))));

        if fmt == CompareFormat::Md {
            let (rows, bullets) = parse_device_page_md(&content);
            assert_eq!(rows.len(), 3);
            assert_eq!(rows[0][2], "pp16@d0");
            assert!(rows[0][3].contains("error: synthetic infr failure"));
            assert_eq!(rows[0][6], "1");
            assert_eq!(rows[1][2], "pp8@d64");
            assert_eq!(rows[1][5], "1.250");
            assert_eq!(rows[2][2], "pp256@d0");
            assert_eq!(rows[2][3], "not run: context");
            assert!(bullets["Host"].contains("xtx-box"));
            assert!(bullets["gatr perf"].contains("unit test lock"));
            assert!(bullets["llama.cpp"].contains("build type `Release`"));
            assert!(content.contains("| Model | Shape | infr reps (min-max) |"));
        } else {
            let v: Value = serde_json::from_str(&content).unwrap();
            assert_eq!(v["run"]["mode"], "standard");
            assert_eq!(v["run"]["complete"], true);
            assert_eq!(v["run"]["host"]["label"], "xtx-box");
            assert_eq!(v["run"]["llama_cpp"]["build_type"], "Release");
            assert_eq!(v["run"]["llama_cpp"]["checkout_matches_build"], true);
            assert_eq!(v["run"]["gatr_perf"]["what"], "unit test lock");
            assert_eq!(v["run"]["device"]["infr"]["vendor"], "amd");
            assert_eq!(v["run"]["device"]["llama_cpp"]["backends"], "Vulkan");
            assert_eq!(v["run"]["settings"]["tuning"]["hash"], "0123abcd");
            assert_eq!(v["run"]["load"]["start_1min"], 0.42);
            assert_eq!(v["run"]["load"]["end_1min"], 0.51);
            assert_eq!(v["models"][0]["cells"][1]["ratio"], 1.25);
        }
    }

    // 2. `--sweep` in MD and JSON.
    for fmt in [CompareFormat::Md, CompareFormat::Json] {
        let out_dir = TestDir::new("sweep-run");
        let mut run_info = RunInfo::start(
            CompareMode::Sweep,
            "98a401a02",
            "0.12.0",
            "Vulkan0",
            99,
            1,
            1,
            sweep_arm_order("Vulkan0", 99),
            0,
            0,
            "llama-bench",
            Some("Release"),
            redacted_probe(&home, gguf.path()),
        );
        let writer =
            CompareWriter::buffered(fmt, Some(out_dir.path()), &run_info.start_utc).unwrap();
        let stopped_flag = Arc::new(std::sync::atomic::AtomicBool::new(false));
        let stop = Stop::when(|| false);
        run_sweep_with(
            std::slice::from_ref(&model_str),
            64,
            1,
            "Vulkan0",
            99,
            &stop,
            std::time::Duration::ZERO,
            &mut run_info,
            writer,
            |m| {
                let (name, quant) = crate::compare::model_name_quant(m, &mb.gguf_path);
                Ok((StubRunner::new(Arc::clone(&stopped_flag)), name, quant))
            },
        )
        .unwrap();
        let file = std::fs::read_dir(out_dir.path())
            .unwrap()
            .next()
            .unwrap()
            .unwrap()
            .path();
        let content = std::fs::read_to_string(&file).unwrap();
        if fmt == CompareFormat::Md {
            let (rows, _) = parse_device_page_md(&content);
            assert_eq!(rows.len(), 4);
            assert!(content.contains("BIGGEST GAPS (infr/llama, worst first):"));
            assert!(!content.contains("Per-rep spread, each run's first rep"));
        } else {
            let v: Value = serde_json::from_str(&content).unwrap();
            assert_eq!(v["run"]["mode"], "sweep");
            assert_eq!(v["models"][0]["metrics"].as_array().unwrap().len(), 4);
            assert_eq!(v["biggest_gaps"].as_array().unwrap().len(), 4);
            assert_eq!(v["biggest_gaps"][0]["infr_t_s"], 250.0);
            assert_eq!(v["biggest_gaps"][0]["llama_cpp_t_s"], 200.0);
        }
    }

    // 3. Single-model (including MTP and DiffusionGemma sections) in MD and JSON.
    for fmt in [CompareFormat::Md, CompareFormat::Json] {
        let out_dir = TestDir::new("single-run");
        let mut run_info = RunInfo::start(
            CompareMode::Single,
            "98a401a02",
            "0.12.0",
            "Vulkan0",
            99,
            1,
            1,
            sweep_arm_order("Vulkan0", 99),
            0,
            0,
            "llama-bench",
            Some("Release"),
            redacted_probe(&home, gguf.path()),
        );
        let writer =
            CompareWriter::buffered(fmt, Some(out_dir.path()), &run_info.start_utc).unwrap();
        let stopped_flag = Arc::new(std::sync::atomic::AtomicBool::new(false));
        let mut runner = StubRunner::new(stopped_flag);
        runner.has_mtp = infr_llama::mtp::mtp_enabled();
        let turn_str = "16,8".to_string();
        let turns = [(&turn_str, (16usize, 8usize))];
        let (name, quant) = crate::compare::model_name_quant(&model_str, &mb.gguf_path);
        run_single_with(
            &runner,
            &name,
            &quant,
            &[64],
            16,
            &turns,
            1,
            "Vulkan0",
            99,
            &mut run_info,
            writer,
        )
        .unwrap();
        let file = std::fs::read_dir(out_dir.path())
            .unwrap()
            .next()
            .unwrap()
            .unwrap()
            .path();
        let content = std::fs::read_to_string(&file).unwrap();
        if fmt == CompareFormat::Md {
            let (rows, _) = parse_device_page_md(&content);
            assert!(!rows.is_empty());
            assert!(!content.contains("Per-rep spread, each run's first rep"));
        } else {
            let v: Value = serde_json::from_str(&content).unwrap();
            assert_eq!(v["run"]["mode"], "single");
            assert_eq!(v["sections"]["context_load"].as_array().unwrap().len(), 1);
            assert_eq!(v["sections"]["reply"].as_array().unwrap().len(), 1);
            assert_eq!(v["sections"]["short_turn"].as_array().unwrap().len(), 8);
            assert_eq!(v["sections"]["turns"][0]["turn"], "16,8");
            assert!(v["sections"]["diffusion_gemma"].is_null());
        }
    }

    // 4. DiffusionGemma single-model JSON + MD.
    let out_dir = TestDir::new("dg-single");
    let mut run_info = RunInfo::start(
        CompareMode::Single,
        "98a401a02",
        "0.12.0",
        "Vulkan0",
        99,
        1,
        1,
        sweep_arm_order("Vulkan0", 99),
        0,
        0,
        "llama-bench",
        None,
        redacted_probe(&home, gguf.path()),
    );
    let writer = CompareWriter::buffered(
        CompareFormat::Json,
        Some(out_dir.path()),
        &run_info.start_utc,
    )
    .unwrap();
    let mut dg_runner = StubRunner::new(Arc::new(std::sync::atomic::AtomicBool::new(false)));
    dg_runner.is_dg = true;
    run_single_with(
        &dg_runner,
        "dg-model",
        "Q4_K_M",
        &[64],
        16,
        &[],
        1,
        "Vulkan0",
        99,
        &mut run_info,
        writer,
    )
    .unwrap();
    let dg_file = std::fs::read_dir(out_dir.path())
        .unwrap()
        .next()
        .unwrap()
        .unwrap()
        .path();
    let dg_json: Value = serde_json::from_str(&std::fs::read_to_string(&dg_file).unwrap()).unwrap();
    assert_eq!(
        dg_json["sections"]["diffusion_gemma"]["dg_step"]["infr"]["t_s"],
        180.0
    );
    assert_eq!(
        dg_json["sections"]["diffusion_gemma"]["dg_step"]["llama_cpp"]["t_s"],
        150.0
    );
    assert_eq!(
        dg_json["sections"]["diffusion_gemma"]["dg_e2e"]["informational"],
        true
    );
    assert_eq!(
        dg_json["sections"]["diffusion_gemma"]["dg_e2e"]["infr"]["setup_secs"],
        1.25
    );

    // 5. Interrupted `--standard` run via injected stop leaves NO file and NO `.partial`.
    let out_dir = TestDir::new("std-int");
    let depths = vec![64usize];
    let opts = StandardOpts {
        common: CompareOpts {
            dev: "Vulkan0",
            ngl: 99,
            threads: 0,
            reps: 1,
            ubatch: 0,
            llama_bench: "llama-bench",
            format: CompareFormat::Md,
            out_dir: Some(out_dir.path()),
            host_label: None,
            llama_build_type: None,
        },
        depths: &depths,
        gen_tokens: 16,
        turns: &[],
        json_out: None,
    };
    let mut run_info = start_standard_run_info(&opts.common, redacted_probe(&home, gguf.path()));
    let writer =
        CompareWriter::buffered(CompareFormat::Md, Some(out_dir.path()), &run_info.start_utc)
            .unwrap();
    let stopped_flag = Arc::new(std::sync::atomic::AtomicBool::new(false));
    let stop_check = {
        let f = Arc::clone(&stopped_flag);
        Stop::when(move || f.load(std::sync::atomic::Ordering::Relaxed))
    };
    let cells = vec![Cell::pp(16, 0), Cell::pp(8, 64)];
    run_models(
        std::slice::from_ref(&model_str),
        &opts,
        &cells,
        &stop_check,
        &mut run_info,
        writer,
        |_| {
            let mut runner = StubRunner::new(Arc::clone(&stopped_flag));
            runner.stop_after_calls = Some(2);
            let run = crate::compare::standard::ModelRun {
                name: "m".into(),
                quant: "Q4_K_M".into(),
                n_ctx_train: Some(128),
                prov: Default::default(),
                rows: Vec::new(),
                status: None,
            };
            Ok((runner, run))
        },
    )
    .unwrap();
    assert_eq!(
        std::fs::read_dir(out_dir.path()).unwrap().count(),
        0,
        "interrupted run must write no file and leave no .partial"
    );
}

#[test]
fn writer_finish_bytes_match_committed_file() {
    let dir = TestDir::new("writer-bytes");
    let home = Path::new("/sandbox/alice");
    let gguf = synthetic_qwen_gguf("writer-bytes-model");

    for fmt in [CompareFormat::Md, CompareFormat::Json] {
        let mut run_info = RunInfo::start(
            CompareMode::Single,
            "98a401a02",
            "0.12.0",
            "Vulkan0",
            99,
            1,
            1,
            "infr, llama.cpp".into(),
            0,
            0,
            "llama-bench",
            None,
            redacted_probe(home, gguf.path()),
        );
        run_info.close(true, None);
        let mut w = CompareWriter::buffered(fmt, Some(dir.path()), &run_info.start_utc).unwrap();
        w.md_line(DEVICE_TABLE_HEADER);
        w.md_line(&format_device_row(
            "m", "Q4_K_M", "pp512@d0", "100", "80", "1.250",
        ));
        w.md_lines(&run_info.render_md_runs(&[]));
        let doc = json!({ "run": run_info.to_json(), "rows": [] });
        let (bytes, path) = w.finish(&run_info, Some(&doc), false).unwrap();
        let path = path.expect("completed run wrote file");
        assert_eq!(bytes, std::fs::read(&path).unwrap());
    }
}
