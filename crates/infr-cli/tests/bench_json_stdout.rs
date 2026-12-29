//! End-to-end subprocess check: `infr bench --json` must write pure, parseable JSON to `stdout`
//! with no leaked banners, progress lines, or diagnostics (everything else belongs on `stderr`).

mod support;

use std::process::Output;
use support::{TempFile, run_infr_headless, tiny_llama_gguf};

fn parse_clean_json(out: &Output, case: &str) -> serde_json::Value {
    assert!(
        out.status.success(),
        "{case}: command failed ({}):\nstdout:\n{}\nstderr:\n{}",
        out.status,
        String::from_utf8_lossy(&out.stdout),
        String::from_utf8_lossy(&out.stderr),
    );
    serde_json::from_slice(&out.stdout).unwrap_or_else(|e| {
        panic!(
            "{case}: stdout is not clean JSON ({e}):\nstdout:\n{}\nstderr:\n{}",
            String::from_utf8_lossy(&out.stdout),
            String::from_utf8_lossy(&out.stderr),
        )
    })
}

fn parse_bench_row(out: &Output, case: &str) -> serde_json::Value {
    let parsed = parse_clean_json(out, case);
    let arr = parsed
        .as_array()
        .unwrap_or_else(|| panic!("{case}: expected top-level JSON array, got {parsed}"));
    assert_eq!(
        arr.len(),
        1,
        "{case}: expected one bench entry, got {parsed}"
    );
    let row = arr[0].clone();
    let avg_ts = row["avg_ts"]
        .as_f64()
        .unwrap_or_else(|| panic!("{case}: missing numeric avg_ts in {parsed}"));
    assert!(
        avg_ts.is_finite() && avg_ts > 0.0,
        "{case}: avg_ts must be finite and positive, got {avg_ts}"
    );
    let reps = row["reps_ts"]
        .as_array()
        .unwrap_or_else(|| panic!("{case}: missing reps_ts array in {parsed}"));
    assert_eq!(reps.len(), 1, "{case}: expected 1 rep in {parsed}");
    assert_eq!(
        row["workload"].as_str(),
        Some("llama-bench"),
        "{case}: unexpected workload in {parsed}"
    );
    assert!(
        row["device"].is_object(),
        "{case}: missing device object in {parsed}"
    );
    row
}

fn empty_config(tag: &str) -> TempFile {
    let cfg_file = TempFile(std::env::temp_dir().join(format!(
        "infr-bench-json-stdout-{tag}-{}.toml",
        std::process::id()
    )));
    std::fs::write(&cfg_file.0, "").expect("write empty config");
    cfg_file
}

/// `infr bench --json` must emit a single valid JSON array on `stdout` with no banners, progress
/// text, or diagnostic lines mixed in, both under default KV settings and under explicit Q8 KV.
#[test]
fn bench_json_stdout_parses_as_clean_json() {
    let gguf = tiny_llama_gguf("bench-json-stdout", None);
    let cfg_file = empty_config("cpu");
    let model = gguf.path().to_str().expect("utf8 gguf path");

    for (case, extra) in [
        ("default-kv", &[][..]),
        (
            "explicit-q8-kv",
            &["--set", "kv.type_k=q8_0", "--set", "kv.type_v=q8_0"][..],
        ),
    ] {
        let mut args = vec![
            "bench", model, "--dev", "cpu", "-p", "4", "-n", "2", "-r", "1", "--ctx", "64",
            "--json",
        ];
        args.extend_from_slice(extra);
        let out = run_infr_headless(&cfg_file.0, &args);
        let row = parse_bench_row(&out, case);
        let dev = &row["device"];
        assert_eq!(dev["backend"].as_str(), Some("CPU"), "{case}: {row}");
        assert!(dev["index"].is_null(), "{case}: {row}");
        assert!(dev["name"].is_null(), "{case}: {row}");
        assert!(dev["vendor"].is_null(), "{case}: {row}");
        assert!(dev["driver_name"].is_null(), "{case}: {row}");
        assert!(dev["driver_version"].is_null(), "{case}: {row}");
    }
}

/// Live Vulkan GPU check: `infr bench --json` reports the resolved Vulkan device fields matching
/// `infr tune show --json`.
#[cfg(not(target_os = "macos"))]
#[test]
#[ignore = "requires a Vulkan GPU"]
fn bench_json_stdout_vulkan_reports_device_fields() {
    let gguf = tiny_llama_gguf("bench-json-stdout-vulkan", None);
    let cfg_file = empty_config("vulkan");
    let model = gguf.path().to_str().expect("utf8 gguf path");

    let bench_out = run_infr_headless(
        &cfg_file.0,
        &[
            "bench", model, "-p", "4", "-n", "2", "-r", "1", "--ctx", "64", "--json",
        ],
    );
    let row = parse_bench_row(&bench_out, "vulkan");
    let tune_out = run_infr_headless(&cfg_file.0, &["tune", "show", "--json"]);
    let tune = parse_clean_json(&tune_out, "tune-show");

    let dev = &row["device"];
    let tune_dev = &tune["device"];
    assert_eq!(dev["backend"].as_str(), Some("Vulkan"), "{row}");
    assert!(dev["index"].as_u64().is_some(), "{row}");
    let name = dev["name"]
        .as_str()
        .unwrap_or_else(|| panic!("missing device.name in {row}"));
    assert!(!name.is_empty(), "{row}");
    assert_eq!(Some(name), tune_dev["name"].as_str(), "{row}");
    let vendor = dev["vendor"]
        .as_str()
        .unwrap_or_else(|| panic!("missing device.vendor in {row}"));
    assert!(
        ["amd", "intel", "nvidia", "other"].contains(&vendor),
        "unexpected vendor {vendor} in {row}"
    );
    assert_eq!(Some(vendor), tune_dev["vendor"].as_str(), "{row}");
    assert_eq!(dev["driver_name"], tune_dev["driver"], "{row}");
    assert_eq!(dev["driver_version"], tune_dev["driver_version"], "{row}");
}

/// macOS Metal check: `infr bench --dev metal --json` reports the resolved Metal device name and
/// `"Metal"` backend.
#[cfg(target_os = "macos")]
#[test]
fn bench_json_stdout_metal_reports_device_fields() {
    let gguf = tiny_llama_gguf("bench-json-stdout-metal", None);
    let cfg_file = empty_config("metal");
    let model = gguf.path().to_str().expect("utf8 gguf path");

    let out = run_infr_headless(
        &cfg_file.0,
        &[
            "bench", model, "--dev", "metal", "-p", "4", "-n", "2", "-r", "1", "--ctx", "64",
            "--json",
        ],
    );
    let row = parse_bench_row(&out, "metal");
    let dev = &row["device"];
    assert_eq!(dev["backend"].as_str(), Some("Metal"), "{row}");
    assert!(dev["index"].is_null(), "{row}");
    let name = dev["name"]
        .as_str()
        .unwrap_or_else(|| panic!("missing device.name in {row}"));
    assert!(!name.is_empty(), "{row}");
    assert!(dev["vendor"].is_null(), "{row}");
    assert!(dev["driver_name"].is_null(), "{row}");
    assert!(dev["driver_version"].is_null(), "{row}");
}
