use super::diffusion::parse_llama_diffusion_cli_output;
use super::sweep::nan_safe_ratio_cmp;
use super::*;

#[test]
fn compare_translates_llama_metal_device_for_infr() {
    assert_eq!(compare_infr_dev("MTL0"), "metal");
    assert_eq!(compare_infr_dev("mtl0"), "metal");
    assert_eq!(compare_infr_dev("Vulkan1"), "Vulkan1");
    assert_eq!(compare_infr_dev("metal"), "metal");
    assert_eq!(compare_infr_dev("cpu"), "cpu");
}

// ── finding 4: NaN-safe sweep ranking ───────────────────────────────────────────────────────
#[test]
fn nan_safe_ratio_cmp_does_not_panic_and_sinks_nan() {
    use std::cmp::Ordering;
    assert_eq!(nan_safe_ratio_cmp(0.5, 1.5), Ordering::Less);
    assert_eq!(nan_safe_ratio_cmp(2.0, 1.0), Ordering::Greater);
    // A malformed value (0.0/0.0 = NaN) must NOT panic the sort and must sort to the end.
    let mut v = [1.0f64, f64::NAN, 0.5, 2.0];
    v.sort_by(|a, b| nan_safe_ratio_cmp(*a, *b));
    assert_eq!(v[0], 0.5);
    assert_eq!(v[1], 1.0);
    assert_eq!(v[2], 2.0);
    assert!(v[3].is_nan(), "NaN sinks to the end instead of aborting");
}

/// A bench harness whose `infr` is `exe`, for the compare tests below. No model is resolved:
/// these exercise only how the child is spawned and how its outcome is read.
pub(super) fn bench_harness(
    exe: std::path::PathBuf,
    globals: Vec<std::ffi::OsString>,
) -> ModelBench {
    ModelBench {
        exe,
        model: "org/repo:Q4_K_M".into(),
        gguf_path: "m.gguf".into(),
        tok_path: None,
        is_dg: false,
        llama_model_args: Vec::new(),
        llama_bench: "llama-bench".into(),
        dev: "vulkan0".into(),
        ngl: 99,
        threads: 0,
        reps: 1,
        ubatch: 0,
        cfg: Arc::new(Config::default()),
        globals,
    }
}

/// The `infr bench` child of `infr compare` gets the parent's `--config` and every `--set`, so
/// it is measured under the same configuration as the in-process diffusion arm.
#[test]
fn compare_children_inherit_the_global_flags() {
    let overrides = ConfigOverrides {
        config_path: Some("bench.toml".into()),
        sets: vec![
            "kernels.vulkan.tune.attn_flash.splits=2".into(),
            "debug.chat=true".into(),
        ],
        flags: PartialConfig::default(),
    };
    let mb = bench_harness("infr".into(), global_flag_args(&overrides));
    let cmd = mb.bench_command(&["-p", "512"]);
    let args: Vec<String> = cmd
        .get_args()
        .map(|a| a.to_string_lossy().into_owned())
        .collect();
    assert_eq!(
        args[..7],
        [
            "--config",
            "bench.toml",
            "--set",
            "kernels.vulkan.tune.attn_flash.splits=2",
            "--set",
            "debug.chat=true",
            "bench"
        ],
        "{args:?}"
    );
    assert_eq!(args.last().map(String::as_str), Some("--json"));
    // No global flags given: none forwarded.
    assert!(global_flag_args(&ConfigOverrides::default()).is_empty());
}

/// A child that fails is that cell's error and carries its stderr. The child here is this test
/// binary, which rejects the bench flags and exits non-zero — a real failing process on every
/// platform.
#[test]
fn a_failed_bench_child_reports_its_stderr() {
    let exe = std::env::current_exe().expect("test binary path");
    let err = bench_harness(exe, Vec::new())
        .infr_json(&[])
        .expect_err("the child exits non-zero")
        .to_string();
    assert!(err.contains("`infr bench` failed"), "{err}");
    assert!(err.to_lowercase().contains("unrecognized option"), "{err}");
}

/// `parse_llama_diffusion_cli_output` must step over multi-byte UTF-8 characters before the
/// step count or before `" steps over "` without slicing inside a char boundary.
#[test]
fn parse_llama_diffusion_cli_output_handles_multibyte_utf8() {
    let with_prefix = "×25 steps over 1 blocks\n\
        throughput: 6.5 tok/s (256 tok in 39559.95ms), in-step parallel 162 tok/s";
    let res = parse_llama_diffusion_cli_output(with_prefix).expect("valid output");
    assert_eq!(res.steps, 25.0);
    assert_eq!(res.e2e_ts, 6.5);
    assert_eq!(res.step_ts, 162.0);

    let no_digits = "run— steps over 1 blocks\n\
        throughput: 6.5 tok/s, in-step parallel 162 tok/s";
    assert!(parse_llama_diffusion_cli_output(no_digits).is_none());

    let emoji_before = "🚀 steps over 1 blocks\n\
        throughput: 6.5 tok/s, in-step parallel 162 tok/s";
    assert!(parse_llama_diffusion_cli_output(emoji_before).is_none());

    let standard =
        "total time: 39559.95ms, time per step: 1582.40ms (25 steps over 1 blocks, entropy-bound)\n\
        throughput: 6.5 tok/s (256 tok in 39559.95ms), in-step parallel 162 tok/s";
    let res = parse_llama_diffusion_cli_output(standard).expect("standard output");
    assert_eq!(res.steps, 25.0);
    assert_eq!(res.e2e_ts, 6.5);
    assert_eq!(res.step_ts, 162.0);
}

/// Everything the code under test logs, for the test that must see a cell's error.
fn logged(run: impl FnOnce()) -> String {
    use std::sync::Mutex;
    struct Sink(Arc<Mutex<Vec<u8>>>);
    impl std::io::Write for Sink {
        fn write(&mut self, buf: &[u8]) -> std::io::Result<usize> {
            self.0.lock().expect("log buffer").extend_from_slice(buf);
            Ok(buf.len())
        }
        fn flush(&mut self) -> std::io::Result<()> {
            Ok(())
        }
    }
    let buffer = Arc::new(Mutex::new(Vec::new()));
    let sink = buffer.clone();
    let subscriber = tracing_subscriber::fmt()
        .with_writer(move || Sink(sink.clone()))
        .finish();
    tracing::subscriber::with_default(subscriber, run);
    let bytes = buffer.lock().expect("log buffer").clone();
    String::from_utf8(bytes).expect("the log is UTF-8")
}

#[test]
fn a_failed_infr_cell_logs_what_it_said() {
    let log = logged(|| {
        print_compare_row(
            "pp512@d0".into(),
            Err(anyhow::anyhow!("the child ran out of memory")),
            Some(1.0),
        )
    });
    assert!(log.contains("pp512@d0"), "{log}");
    assert!(log.contains("the child ran out of memory"), "{log}");
}

/// A `llama-bench` or `llama-cli` that cannot be started says why, instead of an unexplained
/// `NA` in the table.
#[test]
fn a_llama_tool_that_cannot_start_is_logged() {
    let dir = std::env::temp_dir().join(format!("infr-no-such-{}", std::process::id()));
    let mut mb = bench_harness("infr".into(), Vec::new());
    mb.llama_bench = dir.join("llama-bench").to_string_lossy().into_owned();
    let log = logged(|| assert_eq!(mb.llama(512, 0, &[]), None));
    assert!(
        log.contains("llama-bench") && log.contains("np=512"),
        "{log}"
    );
    let log = logged(|| assert_eq!(mb.llama_cli_mtp(1), None));
    assert!(log.contains("llama-cli"), "{log}");
}

/// A `llama-bench` that has no row for the shape says so. Unix only: the stub is a script.
#[cfg(unix)]
#[test]
fn a_llama_bench_without_the_row_is_logged() {
    use std::os::unix::fs::PermissionsExt;
    let dir = std::env::temp_dir().join(format!("infr-no-row-{}", std::process::id()));
    std::fs::create_dir_all(&dir).expect("stub directory");
    let exe = dir.join("llama-bench");
    std::fs::write(&exe, "#!/bin/sh\necho '[]'\n").expect("write the stub");
    std::fs::set_permissions(&exe, std::fs::Permissions::from_mode(0o755)).expect("chmod");
    let mut mb = bench_harness("infr".into(), Vec::new());
    mb.llama_bench = exe.to_string_lossy().into_owned();
    let log = logged(|| assert_eq!(mb.llama(512, 0, &[]), None));
    std::fs::remove_dir_all(&dir).ok();
    assert!(log.contains("no `avg_ts` row for np=512"), "{log}");
}

/// `cmd_compare` and `cmd_compare_sweep` both gate the MTP arm on `mtp_enabled()`.
#[test]
fn compare_mtp_arm_respects_mtp_enabled() {
    assert!(!should_compare_mtp(false));
    assert_eq!(should_compare_mtp(true), infr_llama::mtp::mtp_enabled());
}
