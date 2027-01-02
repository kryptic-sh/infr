use super::diffusion::parse_llama_diffusion_cli_output;
use super::reps::Run;
use super::runner::{CellRow, Side};
use super::stop::Stopped;
use super::sweep::{RankedGap, nan_safe_ratio_cmp, push_ranked};
use super::*;
use crate::test_log::logged;

#[test]
fn compare_translates_llama_metal_device_for_infr() {
    assert_eq!(compare_infr_dev("MTL0"), "metal");
    assert_eq!(compare_infr_dev("mtl0"), "metal");
    assert_eq!(compare_infr_dev("Vulkan1"), "Vulkan1");
    assert_eq!(compare_infr_dev("metal"), "metal");
    assert_eq!(compare_infr_dev("cpu"), "cpu");
}

// ── NaN-safe sweep ranking ───────────────────────────────────────────────────────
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
        stop: Stop::latch(),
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
    let cmd = mb.bench_command(1, &["-p", "512"]);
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

/// When `prof.out` is configured, each `infr bench` child gets its own per-model path via
/// `--set prof.out=...` so neither a diffusion-gemma parent nor later models overwrite earlier
/// profiles. Any inherited `--set prof.out=...` is replaced so the child does not reject a
/// duplicate `--set` key.
#[test]
fn compare_children_get_a_per_model_prof_out_when_configured() {
    let base_with_ext = Path::new("profiles").join("run.json");
    let mut cfg = Config::default();
    cfg.prof.out = Some(base_with_ext);
    let cfg = Arc::new(cfg);
    let overrides = ConfigOverrides {
        config_path: Some("bench.toml".into()),
        sets: vec![
            "prof.out=profiles/run.json".into(),
            "debug.chat=true".into(),
        ],
        flags: PartialConfig::default(),
    };
    let globals = global_flag_args(&overrides);

    let mut mb_a = bench_harness("infr".into(), globals.clone());
    mb_a.cfg = Arc::clone(&cfg);
    mb_a.model = "org/repo:Q4_K_M".into();
    let args_a: Vec<String> = mb_a
        .bench_command(1, &["-p", "512"])
        .get_args()
        .map(|a| a.to_string_lossy().into_owned())
        .collect();
    let expected_a = format!(
        "prof.out={}",
        Path::new("profiles")
            .join("run-org-repo-Q4_K_M.json")
            .display()
    );
    assert_eq!(
        args_a[..7],
        [
            "--config",
            "bench.toml",
            "--set",
            "debug.chat=true",
            "--set",
            expected_a.as_str(),
            "bench",
        ],
        "{args_a:?}"
    );
    assert_eq!(
        args_a.iter().filter(|a| a.starts_with("prof.out=")).count(),
        1,
        "inherited --set prof.out must be replaced, not duplicated: {args_a:?}"
    );

    // A second model gets a distinct filename under the same parent directory and extension.
    let mut mb_b = bench_harness("infr".into(), globals);
    mb_b.cfg = cfg;
    mb_b.model = "other/model:Q8_0".into();
    let args_b: Vec<String> = mb_b
        .bench_command(1, &["-p", "512"])
        .get_args()
        .map(|a| a.to_string_lossy().into_owned())
        .collect();
    let expected_b = format!(
        "prof.out={}",
        Path::new("profiles")
            .join("run-other-model-Q8_0.json")
            .display()
    );
    assert!(args_b.contains(&expected_b), "{args_b:?}");
    assert_ne!(expected_a, expected_b);

    // Without an extension, the sanitized model tag is appended directly to the stem.
    let mut no_ext_cfg = Config::default();
    no_ext_cfg.prof.out = Some(Path::new("profiles").join("run"));
    let mut mb_no_ext = bench_harness("infr".into(), Vec::new());
    mb_no_ext.cfg = Arc::new(no_ext_cfg);
    mb_no_ext.model = "org/repo:Q4_K_M".into();
    let args_no_ext: Vec<String> = mb_no_ext
        .bench_command(1, &["-p", "512"])
        .get_args()
        .map(|a| a.to_string_lossy().into_owned())
        .collect();
    let expected_no_ext = format!(
        "prof.out={}",
        Path::new("profiles").join("run-org-repo-Q4_K_M").display()
    );
    assert_eq!(
        args_no_ext[..3],
        ["--set", expected_no_ext.as_str(), "bench"],
        "{args_no_ext:?}"
    );
}

/// When `prof.out` is `None`, `bench_command` adds no `--set prof.out=...` argument.
#[test]
fn compare_children_omit_prof_out_when_unconfigured() {
    let mb = bench_harness("infr".into(), Vec::new());
    let args: Vec<String> = mb
        .bench_command(1, &["-p", "512"])
        .get_args()
        .map(|a| a.to_string_lossy().into_owned())
        .collect();
    assert!(
        !args.iter().any(|a| a.contains("prof.out")),
        "unexpected prof.out arg: {args:?}"
    );
    assert_eq!(args[0], "bench", "{args:?}");
}

/// A child that fails is that cell's error and carries its stderr. The child here is this test
/// binary, which rejects the bench flags and exits non-zero — a real failing process on every
/// platform.
#[test]
fn a_failed_bench_child_reports_its_stderr() {
    let exe = std::env::current_exe().expect("test binary path");
    let err = bench_harness(exe, Vec::new())
        .infr_json(1, &[])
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

    let standard = "total time: 39559.95ms, time per step: 1582.40ms (25 steps over 1 blocks, entropy-bound)\n\
        throughput: 6.5 tok/s (256 tok in 39559.95ms), in-step parallel 162 tok/s";
    let res = parse_llama_diffusion_cli_output(standard).expect("standard output");
    assert_eq!(res.steps, 25.0);
    assert_eq!(res.e2e_ts, 6.5);
    assert_eq!(res.step_ts, 162.0);
}

#[test]
fn a_bad_turn_is_refused_before_the_model_is_resolved() {
    let cfg = Arc::new(Config::default());
    let turns = ["nope".to_string()];
    let common = CompareOpts {
        dev: "Vulkan0",
        ngl: 99,
        threads: 0,
        reps: 1,
        ubatch: 0,
        llama_bench: "",
        format: CompareFormat::Md,
        out_dir: None,
        host_label: None,
        llama_build_type: None,
    };
    // A repo id the hub refuses before any request, so resolving it fails too.
    let err = cmd_compare(
        "org/re po",
        &[],
        1,
        &turns,
        &common,
        &cfg,
        &ConfigOverrides::default(),
    )
    .expect_err("a bad --turn");
    assert!(err.to_string().contains("--turn"), "{err}");
}

/// Only the file name changes: a directory named after `llama-bench` stays as it is.
#[test]
fn llama_cli_sits_beside_llama_bench() {
    let mut mb = bench_harness("infr".into(), Vec::new());
    mb.llama_bench = "/x/llama-bench-build/llama-bench.exe".into();
    assert_eq!(
        mb.llama_cli_path(),
        Path::new("/x/llama-bench-build/llama-cli.exe")
    );
    mb.llama_bench = "bench".into();
    assert_eq!(mb.llama_cli_path(), Path::new("llama-cli"));
}

/// An override whose path is not UTF-8 is used, not passed over.
#[cfg(unix)]
#[test]
fn a_diffusion_cli_override_need_not_be_utf8() {
    use std::os::unix::ffi::OsStringExt;
    let explicit = std::ffi::OsString::from_vec(b"/x/\xff/llama-diffusion-cli".to_vec());
    assert_eq!(
        ModelBench::find_diffusion_cli(Some(explicit.clone()), None, false),
        PathBuf::from(explicit)
    );
}

/// The model's path reaches `llama-cli` byte for byte. Linux only: it needs a file system that
/// takes a name that is not UTF-8.
#[cfg(target_os = "linux")]
#[test]
fn llama_cli_gets_a_model_path_that_is_not_utf8() {
    use std::os::unix::{ffi::OsStrExt, fs::PermissionsExt};
    let dir = std::env::temp_dir().join(format!("infr-non-utf8-{}", std::process::id()));
    std::fs::create_dir_all(&dir).expect("stub directory");
    let gguf = dir.join(std::ffi::OsStr::from_bytes(b"m\xff.gguf"));
    std::fs::write(&gguf, b"").expect("write the model");
    let cli = dir.join("llama-cli");
    let script = "#!/bin/sh\ntest -e \"$2\" && echo 'Generation: 5 t/s'\n";
    std::fs::write(&cli, script).expect("write the stub");
    std::fs::set_permissions(&cli, std::fs::Permissions::from_mode(0o755)).expect("chmod");
    let mut mb = bench_harness("infr".into(), Vec::new());
    mb.llama_bench = dir.join("llama-bench").to_string_lossy().into_owned();
    mb.gguf_path = gguf;
    let rate = mb.llama_cli_mtp(1);
    std::fs::remove_dir_all(&dir).ok();
    assert_eq!(rate, Some(5.0));
}

/// The MTP measurement a file that cannot be read goes without is warned about with the reason.
#[test]
fn an_unreadable_model_says_why_it_has_no_mtp_measurement() {
    let path = std::env::temp_dir().join(format!("infr-no-mtp-peek-{}.gguf", std::process::id()));
    let reason = std::fs::File::open(&path)
        .expect_err("no such file")
        .to_string();
    let mut bench = bench_harness("infr".into(), Vec::new());
    bench.gguf_path = path.clone();
    let log = logged(|| assert!(!bench.has_mtp_head()));
    assert!(log.contains("no MTP measurement"), "{log}");
    assert_eq!(log.matches(&reason).count(), 1, "{log}");
    assert!(log.contains(&path.display().to_string()), "{log}");
}

fn bench_harness_with_kv(
    type_k: Option<infr_core::DType>,
    type_v: Option<infr_core::DType>,
) -> ModelBench {
    let mut cfg = Config::default();
    cfg.kv.type_k = type_k;
    cfg.kv.type_v = type_v;
    let mut mb = bench_harness("infr".into(), Vec::new());
    mb.cfg = Arc::new(cfg);
    mb
}

fn llama_argv(mb: &ModelBench, args: &[&str]) -> Vec<String> {
    mb.llama_command(1, args)
        .expect("llama-bench command")
        .get_args()
        .map(|a| a.to_string_lossy().into_owned())
        .collect()
}

/// Unset and explicit f16 KV formats add neither `-ctk` nor `-ctv`, keeping the command line
/// llama-bench saw before configured KV formats were forwarded.
#[test]
fn compare_llama_command_omits_kv_flags_by_default_and_for_f16() {
    let expected: Vec<&str> = vec![
        "-ngl", "99", "-dev", "vulkan0", "-fa", "auto", "-r", "1", "-o", "json", "-p", "512",
    ];
    for mb in [
        bench_harness_with_kv(None, None),
        bench_harness_with_kv(Some(infr_core::DType::F16), Some(infr_core::DType::F16)),
    ] {
        let args = llama_argv(&mb, &["-p", "512"]);
        assert_eq!(args, expected, "{args:?}");
        assert!(!args.iter().any(|a| a == "-ctk" || a == "-ctv"), "{args:?}");
    }
}

/// A configured `kv.type_k` / `kv.type_v` reaches llama-bench as `-ctk` / `-ctv` with
/// llama-bench's own dtype spelling, and one side alone forwards only its own flag.
#[test]
fn compare_llama_command_forwards_configured_kv_types() {
    let mb = bench_harness_with_kv(Some(infr_core::DType::Q8_0), Some(infr_core::DType::Q8_0));
    let args = llama_argv(&mb, &["-p", "512"]);
    assert_eq!(
        &args[args.len() - 6..],
        ["-ctk", "q8_0", "-ctv", "q8_0", "-p", "512"],
        "{args:?}"
    );

    let only_k = bench_harness_with_kv(Some(infr_core::DType::Q8_0), None);
    let args = llama_argv(&only_k, &["-p", "512"]);
    assert!(args.windows(2).any(|w| w == ["-ctk", "q8_0"]), "{args:?}");
    assert!(!args.iter().any(|a| a == "-ctv"), "{args:?}");

    let only_v = bench_harness_with_kv(None, Some(infr_core::DType::Q8_0));
    let args = llama_argv(&only_v, &["-p", "512"]);
    assert!(args.windows(2).any(|w| w == ["-ctv", "q8_0"]), "{args:?}");
    assert!(!args.iter().any(|a| a == "-ctk"), "{args:?}");

    for (dt, spelling) in [
        (infr_core::DType::F32, "f32"),
        (infr_core::DType::Bf16, "bf16"),
        (infr_core::DType::Q4_0, "q4_0"),
        (infr_core::DType::Q4_1, "q4_1"),
        (infr_core::DType::Q5_0, "q5_0"),
        (infr_core::DType::Q5_1, "q5_1"),
        (infr_core::DType::Iq4Nl, "iq4_nl"),
    ] {
        let mb = bench_harness_with_kv(Some(dt), Some(dt));
        let args = llama_argv(&mb, &[]);
        assert!(
            args.windows(2).any(|w| w == ["-ctk", spelling]),
            "{dt:?}: {args:?}"
        );
        assert!(
            args.windows(2).any(|w| w == ["-ctv", spelling]),
            "{dt:?}: {args:?}"
        );
    }
}

/// A KV format llama-bench has no cache for (the infr-only TurboQuant types) is refused by config
/// key and format name, on every Turbo variant and both sides.
#[test]
fn compare_llama_command_refuses_infr_only_kv_types() {
    for (dt, spelling) in [
        (infr_core::DType::Turbo2, "turbo2"),
        (infr_core::DType::Turbo3, "turbo3"),
        (infr_core::DType::Turbo4, "turbo4"),
    ] {
        for (is_k, key) in [(true, "kv.type_k"), (false, "kv.type_v")] {
            let (type_k, type_v) = if is_k {
                (Some(dt), Some(infr_core::DType::Q8_0))
            } else {
                (Some(infr_core::DType::Q8_0), Some(dt))
            };
            let mb = bench_harness_with_kv(type_k, type_v);
            let err = mb
                .llama_command(1, &["-p", "512"])
                .expect_err("infr-only KV type has no llama-bench format");
            let msg = format!("{err:#}");
            assert!(msg.contains(key) && msg.contains(spelling), "{key}: {msg}");
        }
    }
}

/// Every compare command refuses an infr-only KV format before a model is resolved.
#[test]
fn compare_commands_refuse_infr_only_kv_types_before_resolving_a_model() {
    let model = "org/re po".to_string();
    let turns = ["2048,256".to_string()];
    let depths = [16384usize];
    let common = CompareOpts {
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
    };
    let opts = StandardOpts {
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
        depths: &depths,
        gen_tokens: 256,
        turns: &turns,
        json_out: None,
    };
    for (dt, spelling) in [
        (infr_core::DType::Turbo2, "turbo2"),
        (infr_core::DType::Turbo3, "turbo3"),
        (infr_core::DType::Turbo4, "turbo4"),
    ] {
        for (is_k, key) in [(true, "kv.type_k"), (false, "kv.type_v")] {
            let mut cfg = Config::default();
            if is_k {
                cfg.kv.type_k = Some(dt);
            } else {
                cfg.kv.type_v = Some(dt);
            }
            let cfg = Arc::new(cfg);
            let overrides = ConfigOverrides::default();
            let checks = [
                (
                    "cmd_compare",
                    cmd_compare("org/re po", &[], 1, &turns, &common, &cfg, &overrides)
                        .expect_err("cmd_compare refuses an infr-only KV type"),
                ),
                (
                    "cmd_compare_standard",
                    cmd_compare_standard(std::slice::from_ref(&model), &opts, &cfg, &overrides)
                        .expect_err("cmd_compare_standard refuses an infr-only KV type"),
                ),
                (
                    "cmd_compare_sweep",
                    cmd_compare_sweep(
                        std::slice::from_ref(&model),
                        4096,
                        &common,
                        &cfg,
                        &overrides,
                    )
                    .expect_err("cmd_compare_sweep refuses an infr-only KV type"),
                ),
            ];
            for (command, err) in checks {
                let msg = format!("{err:#}");
                assert!(
                    msg.contains(key) && msg.contains(spelling),
                    "{command} / {key}: {msg}"
                );
            }
        }
    }
}

/// The MTP and diffusion-gemma oracle arms forward configured KV cache formats to their CLIs
/// (`-ctk` / `-ctv`) and omit them for unset or f16.
#[test]
fn compare_cli_arms_forward_configured_kv_types() {
    let arm_args = |mb: &ModelBench| -> Vec<Vec<String>> {
        [
            mb.llama_cli_mtp_command(Path::new("llama-cli"), "128")
                .expect("llama-cli command"),
            mb.llama_diffusion_command(Path::new("llama-diffusion-cli"), false, "256")
                .expect("llama-diffusion-cli command"),
        ]
        .iter()
        .map(|cmd| {
            cmd.get_args()
                .map(|a| a.to_string_lossy().into_owned())
                .collect()
        })
        .collect()
    };

    let mb = bench_harness_with_kv(Some(infr_core::DType::Q8_0), Some(infr_core::DType::Q8_0));
    for args in arm_args(&mb) {
        assert!(args.windows(2).any(|w| w == ["-ctk", "q8_0"]), "{args:?}");
        assert!(args.windows(2).any(|w| w == ["-ctv", "q8_0"]), "{args:?}");
    }

    for mb in [
        bench_harness_with_kv(None, None),
        bench_harness_with_kv(Some(infr_core::DType::F16), Some(infr_core::DType::F16)),
    ] {
        for args in arm_args(&mb) {
            assert!(!args.iter().any(|a| a == "-ctk" || a == "-ctv"), "{args:?}");
        }
    }
}

/// `cmd_compare` and `cmd_compare_sweep` both gate the MTP arm on `mtp_enabled()`.
#[test]
fn compare_mtp_arm_respects_mtp_enabled() {
    assert!(!should_compare_mtp(false));
    assert_eq!(should_compare_mtp(true), infr_llama::mtp::mtp_enabled());
}

/// A `llama-bench` or `llama-cli` that cannot be started says why, instead of an unexplained
/// failure.
#[test]
fn a_llama_tool_that_cannot_start_is_logged() {
    let dir = std::env::temp_dir().join(format!("infr-no-such-{}", std::process::id()));
    let mut mb = bench_harness("infr".into(), Vec::new());
    mb.llama_bench = dir.join("llama-bench").to_string_lossy().into_owned();
    let log = logged(|| assert_eq!(mb.llama(&Cell::pp(512, 0)), None));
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
    let log = logged(|| assert_eq!(mb.llama(&Cell::pp(512, 0)), None));
    std::fs::remove_dir_all(&dir).ok();
    assert!(log.contains("no row for np=512"), "{log}");
}

#[test]
fn a_compare_or_sweep_cell_with_slow_reps_has_no_ratio_and_is_not_ranked() {
    let side = |rates: [f64; 3]| {
        let reps = rates.map(|ts| Rep { ts, secs: 2.0 }).to_vec();
        Side::Ran(vec![Run::new(&Cell::pp(512, 0), reps, 1)])
    };
    let steady = || side([100.0, 100.0, 100.0]);
    let bad = || side([100.0, 100.0, 10.0]);
    let row = CellRow::new("m", "q", &Cell::pp(512, 0), false, None, steady(), bad());
    assert_eq!(
        row.table_row(),
        "| m | q | pp512@d0 | 100 | 55.0\u{a7} | not comparable: slow reps (llama.cpp) | 1 |"
    );
    assert_eq!(row.ratio(), None);

    let mut ranked = Vec::new();
    for (infr, llama) in [(bad(), steady()), (steady(), bad()), (steady(), steady())] {
        let r = CellRow::new("m", "q", &Cell::pp(512, 0), false, None, infr, llama);
        push_ranked(&r, &mut ranked);
    }
    assert_eq!(
        ranked,
        [RankedGap {
            model: "m".to_string(),
            quant: "q".to_string(),
            metric: "pp512@d0".to_string(),
            infr_ts: 100.0,
            llama_ts: 100.0,
            ratio: 1.0,
        }]
    );
}

/// The diffusion run compare makes in its own process is not started once a stop is requested:
/// its model, which is not there, is not opened.
#[test]
fn a_stop_starts_no_diffusion_run() {
    let mut mb = bench_harness("infr".into(), Vec::new());
    mb.stop = Stop::when(|| true);
    let err = mb.dg_infr(1).err().expect("no run");
    assert!(err.is::<Stopped>(), "{err:#}");
}

/// Verify `Stop` guards on the MTP runner functions directly. Unix only: the stubs are scripts.
#[cfg(unix)]
#[test]
fn a_stop_starts_no_further_mtp_process_and_keeps_no_cut_one() {
    use super::standard::tests::stubs::Stub;
    /// A tool that notes its run beside itself and prints `line`.
    fn tool(line: &str) -> Stub {
        Stub::new(&format!(
            "[ $# -eq 0 ] && exit 0\necho run >> \"$(dirname \"$0\")/runs\"\necho '{line}'"
        ))
    }
    // A `llama-cli` beside the `llama-bench` the harness is given, and a stop that is
    // requested once it has run, or from the start.
    let harness = |cli: &Stub, stopped: bool| {
        std::fs::rename(&cli.exe, cli.dir.join("llama-cli")).expect("name the stub");
        let mut mb = bench_harness("infr".into(), Vec::new());
        mb.llama_bench = cli.dir.join("llama-bench").to_string_lossy().into_owned();
        let runs = cli.dir.join("runs");
        mb.stop = Stop::when(move || stopped || runs.exists());
        mb
    };
    let ran = |stub: &Stub| std::fs::read_to_string(stub.dir.join("runs")).unwrap_or_default();

    // llama-cli reports the rate of the reply a signal cut.
    let cli = tool("Generation: 5 t/s");
    assert_eq!(harness(&cli, false).llama_cli_mtp(1), None);
    assert_eq!(ran(&cli), "run\n");

    let cli = tool("killed");
    let said = logged(|| assert_eq!(harness(&cli, false).llama_cli_mtp(1), None));
    assert!(!said.contains("parseable"), "{said}");

    let cli = tool("Generation: 5 t/s");
    assert_eq!(harness(&cli, true).llama_cli_mtp(1), None);
    assert_eq!(ran(&cli), "", "no process once a stop is requested");

    let infr = tool(r#"[{"mtp_ts": 5}]"#);
    let mut mb = bench_harness(infr.exe.clone(), Vec::new());
    mb.stop = Stop::when(|| true);
    assert!(mb.infr_mtp(&[]).unwrap_err().is::<Stopped>());
    assert_eq!(ran(&infr), "", "infr was not started");
}

/// `infr compare`'s MTP arm asks `infr bench` for `--mtp` explicitly: plain `infr bench` matches
/// `llama-bench` and never loads an MTP head, so without the flag the child would report no
/// `mtp_ts` at all.
#[cfg(unix)]
#[test]
fn the_infr_mtp_arm_asks_bench_for_mtp() {
    use super::runner::BenchRunner;
    use super::standard::tests::stubs::Stub;
    let stub = Stub::new("echo \"$@\" > \"$(dirname \"$0\")/args\"\necho '[{\"mtp_ts\": 5}]'");
    let mb = bench_harness(stub.exe.clone(), Vec::new());
    assert_eq!(mb.run_infr_mtp(128).expect("the stub's mtp_ts"), 5.0);
    let recorded = std::fs::read_to_string(stub.dir.join("args")).expect("recorded args");
    let args: Vec<&str> = recorded.split_whitespace().collect();
    for want in ["bench", "--mtp", "-p", "0", "-n", "128", "--json"] {
        assert!(args.contains(&want), "{want} missing from {args:?}");
    }
}

/// `compare` has no llama.cpp arm for an encoder, so it says so before running anything.
#[test]
fn compare_refuses_an_embedding_model_by_name() {
    let model = crate::embed_fixture::llama_embed_gguf("compare-embed");
    let path = model.path().to_str().expect("a UTF-8 path");
    let cfg = Arc::new(Config::default());
    let e = ModelBench::new(path, "cpu", 0, 1, 1, 512, "llama-bench", cfg, &[])
        .map(drop)
        .unwrap_err();
    assert!(
        format!("{e:#}").contains("embedding model, which `infr compare` does not measure"),
        "{e:#}"
    );
}
