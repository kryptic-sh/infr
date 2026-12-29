//! End-to-end: a `SIGTERM` to `infr compare --standard` in the middle of a cell lets the running
//! child end, starts no other, and still prints the whole result. `llama-bench` is a script that
//! signals the process that started it; `infr bench` is this binary on a tiny model on the CPU.

#![cfg(unix)]

mod support;

use infr_testkit::gguf::{Meta, SyntheticModel, TempGguf};
use serde_json::Value;
use std::io::{BufRead, BufReader, Read};
use std::os::unix::fs::PermissionsExt;
use std::path::Path;
use std::process::{Command, Stdio};
use support::{TempFile, infr_headless, run_infr_headless, tiny_llama_gguf};

/// A file of this process's own, removed at the end.
fn temp(name: &str) -> TempFile {
    TempFile(std::env::temp_dir().join(format!("infr-compare-stop-{}-{name}", std::process::id())))
}

fn path(file: &TempFile) -> &str {
    file.0.to_str().expect("utf8 path")
}

/// Make `file` the `sh` script `body`.
fn script(file: &Path, body: &str) {
    std::fs::write(file, format!("#!/bin/sh\n{body}\n")).expect("write stub");
    std::fs::set_permissions(file, std::fs::Permissions::from_mode(0o755)).expect("chmod");
}

/// A `llama-bench` that notes its run in `log` and signals its parent, `infr compare`, then ends
/// the run whole, `-r` reps of 2 s.
fn signalling_llama_bench(file: &Path, log: &Path) {
    script(
        file,
        &format!(
            r#"r=1
p=0
g=0
while [ $# -gt 0 ]; do
  [ "$1" = -r ] && r=$2
  [ "$1" = -p ] && p=$2
  [ "$1" = -n ] && g=$2
  shift
done
echo run >> "{log}"
kill -TERM $PPID
awk -v r="$r" -v p="$p" -v g="$g" 'function list(v,   i, s) {{
  s = v; for (i = 1; i < r; i++) s = s ", " v; return s }}
BEGIN {{ printf "[{{\"n_prompt\": %d, \"n_gen\": %d, ", p, g;
  printf "\"samples_ts\": [%s], \"samples_ns\": [%s]}}]", list(1), list(2000000000) }}'"#,
            log = log.display()
        ),
    );
}

/// The single-model mode prints the row the signal came in and nothing after it.
#[test]
fn sigterm_ends_a_single_model_run_after_its_row() {
    let gguf = tiny_llama_gguf("compare-stop-single", None);
    let (cfg, log, llama) = (
        temp("single.toml"),
        temp("single-runs"),
        temp("single-bench"),
    );
    std::fs::write(&cfg.0, "").expect("write empty config");
    signalling_llama_bench(&llama.0, &log.0);

    let output = run_infr_headless(
        &cfg.0,
        &[
            "compare",
            gguf.path().to_str().expect("utf8 path"),
            "--llama-bench",
            path(&llama),
            "--dev",
            "cpu",
            "--ngl",
            "0",
            "--ctx",
            "16",
            "-r",
            "1",
        ],
    );
    let stdout = String::from_utf8_lossy(&output.stdout);
    let stderr = String::from_utf8_lossy(&output.stderr);
    assert_eq!(output.status.code(), Some(128 + 15), "{stderr}");
    assert_eq!(
        std::fs::read_to_string(&log.0).expect("llama-bench ran"),
        "run\n"
    );
    let rows: Vec<&str> = stdout
        .lines()
        .filter(|l| {
            l.starts_with("| ")
                && !l.starts_with("| Model ")
                && !l.starts_with("| --- ")
                && ["pp", "tg", "pg"]
                    .iter()
                    .any(|shape| l.contains(&format!("| {shape}")))
        })
        .collect();
    assert_eq!(rows.len(), 1, "{stdout}");
    // Both tools' runs ended whole, so both figures are there.
    assert!(
        !rows[0].contains("error:") && !rows[0].contains("not run:"),
        "{stdout}"
    );
    assert!(!stdout.contains("tg16@d"), "{stdout}");
    assert!(stderr.contains("stopped:"), "{stderr}");
}

/// The diffusion mode, whose llama.cpp runs are one process per rep: the signal starts no
/// further one, a child it ended is not said to print nonsense, and the run says it stopped.
#[test]
fn sigterm_ends_a_diffusion_run_after_its_child() {
    let arch = (
        "general.architecture".to_string(),
        Meta::Str("diffusion-gemma".to_string()),
    );
    // Enough to be routed to the diffusion arm; infr's own run then fails to load it.
    let gguf = TempGguf::write(
        "compare-stop-dg",
        &SyntheticModel {
            meta: vec![arch],
            tensors: Vec::new(),
        },
    );
    let (cfg, log, cli) = (temp("dg.toml"), temp("dg-runs"), temp("dg-cli"));
    std::fs::write(&cfg.0, "").expect("write empty config");
    let whole = "echo 'total time: 1ms (25 steps over 1 blocks)'
echo 'throughput: 6.5 tok/s (256 tok), in-step parallel 162 tok/s'";
    for (case, print) in [("whole", whole), ("cut", "echo killed")] {
        std::fs::remove_file(&log.0).ok();
        script(
            &cli.0,
            &format!(
                "echo run >> \"{log}\"\n[ \"$(wc -l < \"{log}\")\" -eq 1 ] && kill -TERM $PPID\n{print}",
                log = log.0.display()
            ),
        );
        let output = infr_headless(
            &cfg.0,
            &[
                "compare",
                gguf.path().to_str().expect("utf8 path"),
                "--dev",
                "cpu",
                "--ngl",
                "0",
                "-r",
                "3",
            ],
        )
        .env("INFR_LLAMA_DIFFUSION_CLI", &cli.0)
        .output()
        .expect("spawn infr binary");
        let stderr = String::from_utf8_lossy(&output.stderr);
        assert_eq!(output.status.code(), Some(128 + 15), "{case}: {stderr}");
        let runs = std::fs::read_to_string(&log.0).expect("llama-diffusion-cli ran");
        assert_eq!(runs, "run\n", "{case}: {stderr}");
        assert!(stderr.contains("stopped:"), "{case}: {stderr}");
        assert!(!stderr.contains("parseable"), "{case}: {stderr}");
    }
}

#[test]
fn sigterm_ends_a_standard_run_with_the_whole_plan_reported() {
    let gguf = tiny_llama_gguf("compare-stop", None);
    let (cfg, out, log, llama) = (
        temp("config.toml"),
        temp("out.json"),
        temp("runs"),
        temp("llama-bench"),
    );
    std::fs::write(&cfg.0, "").expect("write empty config");
    signalling_llama_bench(&llama.0, &log.0);

    let out_dir = temp("out-dir");
    std::fs::create_dir_all(&out_dir.0).expect("create out-dir");

    let output = run_infr_headless(
        &cfg.0,
        &[
            "compare",
            gguf.path().to_str().expect("utf8 path"),
            "--standard",
            "--format",
            "json",
            "--out-dir",
            out_dir.0.to_str().expect("utf8 path"),
            "--json-out",
            out.0.to_str().expect("utf8 path"),
            "--llama-bench",
            llama.0.to_str().expect("utf8 path"),
            "--dev",
            "cpu",
            "--ngl",
            "0",
            "--ctx",
            "16",
            "-r",
            "1",
        ],
    );
    let stderr = String::from_utf8_lossy(&output.stderr);
    assert_eq!(output.status.code(), Some(128 + 15), "{stderr}");
    let runs = std::fs::read_to_string(&log.0).expect("llama-bench ran");
    assert_eq!(runs, "run\n", "no run after the signal: {stderr}");
    // An interrupted run must write NO final file and leave NO `.partial` in `--out-dir`.
    let leftover: Vec<_> = std::fs::read_dir(&out_dir.0)
        .expect("read out-dir")
        .map(|e| e.unwrap().file_name().to_string_lossy().into_owned())
        .collect();
    std::fs::remove_dir_all(&out_dir.0).ok();
    assert!(
        leftover.is_empty(),
        "interrupted run must leave --out-dir empty, got {leftover:?}"
    );

    let printed: Value = serde_json::from_slice(&output.stdout).expect("stdout is the object");
    let kept: Value = serde_json::from_slice(&std::fs::read(&out.0).expect("the file"))
        .expect("the file is JSON");
    assert_eq!(printed, kept);
    assert_eq!(printed["run"]["complete"], false);
    let cells = printed["models"][0]["cells"].as_array().expect("cells");
    let shapes: Vec<&str> = cells.iter().filter_map(|c| c["shape"].as_str()).collect();
    assert_eq!(shapes.first(), Some(&"pp512@d0"), "{shapes:?}");
    assert_eq!(shapes.last(), Some(&"pg2048,256@d16"), "{shapes:?}");
    // The cell the signal came in kept the round that ended whole.
    assert!(
        cells.iter().any(|c| c["llama_cpp"]["failure"] == "stopped"
            && c["llama_cpp"]["rounds"]
                .as_array()
                .is_some_and(|r| r.len() == 1)),
        "{printed}"
    );
}

/// `--sweep` says it was stopped. The signal is sent once the table's header is out, so the
/// handler is installed, and ends the cooldown that follows it: no model is opened and no tool
/// run.
#[test]
fn sigterm_ends_a_sweep_in_its_cooldown() {
    let cfg = temp("sweep.toml");
    std::fs::write(&cfg.0, "").expect("write empty config");
    let mut child = infr_headless(
        &cfg.0,
        &["compare", "no-such-model.gguf", "--sweep", "--dev", "cpu"],
    )
    .stdout(Stdio::piped())
    .stderr(Stdio::piped())
    .spawn()
    .expect("spawn infr binary");
    let mut stdout = BufReader::new(child.stdout.take().expect("piped stdout"));
    let mut line = String::new();
    while !line.starts_with("| Model ") {
        line.clear();
        let read = stdout.read_line(&mut line).expect("read stdout");
        assert_ne!(read, 0, "no table header");
    }
    let kill = Command::new("sh")
        .args(["-c", &format!("kill -TERM {}", child.id())])
        .status()
        .expect("run kill");
    assert!(kill.success());
    // Read on, so that the child can write the rest.
    let mut rest = String::new();
    stdout.read_to_string(&mut rest).expect("read stdout");
    let output = child.wait_with_output().expect("wait for infr");
    let stderr = String::from_utf8_lossy(&output.stderr);
    assert_eq!(output.status.code(), Some(128 + 15), "{stderr}");
    assert!(stderr.contains("stopped:"), "{stderr}");
}

#[test]
fn completed_out_dir_file_matches_stdout_byte_for_byte() {
    let cfg = temp("outdir.toml");
    std::fs::write(&cfg.0, "").expect("write empty config");

    for fmt in ["md", "json"] {
        let out_dir = temp(&format!("outdir-{fmt}"));
        std::fs::create_dir_all(&out_dir.0).expect("mkdir out-dir");
        let output = run_infr_headless(
            &cfg.0,
            &[
                "compare",
                "no-such-model.gguf",
                "--standard",
                "--dev",
                "cpu",
                "--ngl",
                "0",
                "-r",
                "1",
                "--format",
                fmt,
                "--out-dir",
                path(&out_dir),
            ],
        );
        let stderr = String::from_utf8_lossy(&output.stderr);
        assert!(output.status.success(), "{fmt} failed: {stderr}");

        let files: Vec<_> = std::fs::read_dir(&out_dir.0)
            .expect("read out-dir")
            .map(|e| e.unwrap().path())
            .collect();
        assert_eq!(files.len(), 1, "{files:?}");
        assert!(
            files[0].extension().and_then(|e| e.to_str()) == Some(fmt),
            "{:?}",
            files[0]
        );
        let file_bytes = std::fs::read(&files[0]).expect("read written out-dir file");
        let file_name = files[0]
            .file_name()
            .and_then(|n| n.to_str())
            .unwrap()
            .to_string();
        std::fs::remove_dir_all(&out_dir.0).ok();

        let wrote_line = stderr
            .lines()
            .find(|l| l.starts_with("wrote "))
            .unwrap_or_else(|| panic!("missing `wrote <path>` on stderr: {stderr}"));
        assert!(wrote_line.contains(&file_name), "{wrote_line}");
        assert_eq!(output.stdout, file_bytes);
    }
}
