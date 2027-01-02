//! End-to-end: a stderr that cannot be written (a full disk behind a redirect) changes no exit
//! status. `/dev/full` is Linux's.

#![cfg(target_os = "linux")]

mod support;

use std::fs::File;
use std::process::ExitStatus;
use support::{TempFile, infr_headless, tiny_llama_gguf};

/// Run `infr` with `args` and its stderr on `/dev/full`.
fn status_with_a_full_stderr(args: &[&str]) -> ExitStatus {
    let config = TempFile(infr_testkit::unique_path(
        &std::env::temp_dir(),
        "infr-stderr-full",
        ".toml",
    ));
    std::fs::write(&config.0, "").expect("write empty config");
    let full = File::options()
        .write(true)
        .open("/dev/full")
        .expect("/dev/full");
    infr_headless(&config.0, args)
        .stderr(full)
        .output()
        .expect("spawn infr")
        .status
}

/// `run` logs its backend and prints its rate line, both on stderr.
#[test]
fn a_reply_ends_well_where_stderr_cannot_be_written() {
    let model = tiny_llama_gguf("stderr-full", Some("{{ messages[0].content }}"));
    let model = model.path().to_str().expect("utf8 path");
    let status = status_with_a_full_stderr(&[
        "run",
        model,
        "123",
        "--dev",
        "cpu",
        "--ctx",
        "64",
        "--max-new",
        "2",
    ]);
    assert_eq!(status.code(), Some(0), "{status}");
}

/// A failed command reports on stderr and still exits with its own status.
#[test]
fn a_failure_keeps_its_status_where_stderr_cannot_be_written() {
    let args = ["run", "/nonexistent/model.gguf", "hi", "--dev", "cpu"];
    let status = status_with_a_full_stderr(&args);
    assert_eq!(status.code(), Some(1), "{status}");
}
