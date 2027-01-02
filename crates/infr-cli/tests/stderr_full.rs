//! End-to-end: a stderr that cannot be written (a full disk behind a redirect) changes no exit
//! status. `/dev/full` is Linux's.

#![cfg(target_os = "linux")]

mod support;

use std::fs::File;
use std::process::ExitStatus;
use support::{TempFile, infr_headless, tiny_llama_gguf};

/// Run `infr` with `args`, its stderr on `/dev/full` and `INFR_*` names in `env` added.
fn status_with_a_full_stderr(args: &[&str], env: &[(&str, &str)]) -> ExitStatus {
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
        .envs(env.iter().copied())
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
    let status = status_with_a_full_stderr(
        &[
            "run",
            model,
            "123",
            "--dev",
            "cpu",
            "--ctx",
            "64",
            "--max-new",
            "2",
        ],
        &[],
    );
    assert_eq!(status.code(), Some(0), "{status}");
}

/// A failed command still exits with its own status, and so does the warning about an unknown
/// variable, which is said before any subscriber is installed.
#[test]
fn a_failure_keeps_its_status_where_stderr_cannot_be_written() {
    let args = ["run", "/nonexistent/model.gguf", "hi", "--dev", "cpu"];
    let status = status_with_a_full_stderr(&args, &[]);
    assert_eq!(status.code(), Some(1), "{status}");
    // Put together here: spelled out, the name would have to be listed as a setting infr knows,
    // and it would no longer draw the warning.
    let unknown = ["INFR", "NO_SUCH_SETTING"].join("_");
    let status = status_with_a_full_stderr(&args, &[(unknown.as_str(), "1")]);
    assert_eq!(status.code(), Some(1), "{status}");
}
