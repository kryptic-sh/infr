//! End-to-end subprocess check: `infr bench --json` must write pure, parseable JSON to `stdout`
//! with no leaked banners, progress lines, or diagnostics (everything else belongs on `stderr`).

mod support;

use support::{TempFile, run_infr_headless, tiny_llama_gguf};

/// `infr bench --json` must emit a single valid JSON array on `stdout` with no banners, progress
/// text, or diagnostic lines mixed in, both under default KV settings and under explicit Q8 KV.
#[test]
fn bench_json_stdout_parses_as_clean_json() {
    let gguf = tiny_llama_gguf("bench-json-stdout", None);
    let cfg_file = TempFile(std::env::temp_dir().join(format!(
        "infr-bench-json-stdout-{}.toml",
        std::process::id()
    )));
    std::fs::write(&cfg_file.0, "").expect("write empty config");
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
        assert!(
            out.status.success(),
            "{case}: infr bench failed ({}):\nstdout:\n{}\nstderr:\n{}",
            out.status,
            String::from_utf8_lossy(&out.stdout),
            String::from_utf8_lossy(&out.stderr),
        );
        let parsed: serde_json::Value = serde_json::from_slice(&out.stdout).unwrap_or_else(|e| {
            panic!(
                "{case}: stdout is not clean JSON ({e}):\nstdout:\n{}\nstderr:\n{}",
                String::from_utf8_lossy(&out.stdout),
                String::from_utf8_lossy(&out.stderr),
            )
        });
        let arr = parsed
            .as_array()
            .unwrap_or_else(|| panic!("{case}: expected top-level JSON array, got {parsed}"));
        assert_eq!(
            arr.len(),
            1,
            "{case}: expected one bench entry, got {parsed}"
        );
        let avg_ts = arr[0]["avg_ts"]
            .as_f64()
            .unwrap_or_else(|| panic!("{case}: missing numeric avg_ts in {parsed}"));
        assert!(
            avg_ts.is_finite() && avg_ts > 0.0,
            "{case}: avg_ts must be finite and positive, got {avg_ts}"
        );
        let reps = arr[0]["reps_ts"]
            .as_array()
            .unwrap_or_else(|| panic!("{case}: missing reps_ts array in {parsed}"));
        assert_eq!(reps.len(), 1, "{case}: expected 1 rep in {parsed}");
        assert_eq!(
            arr[0]["workload"].as_str(),
            Some("llama-bench"),
            "{case}: unexpected workload in {parsed}"
        );
    }
}
