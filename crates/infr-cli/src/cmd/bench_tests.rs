use super::diffusion::{DgPlan, dg_bench_jobs, dg_jobs};
use super::report::{bench_json_line, placement_note, spread_note};
use super::*;

#[test]
fn metal_prefill_bench_materializes_depth_and_times_exact_rows() {
    let shallow = metal_bench_shape(4, 0, 0, None);
    assert_eq!(shallow.depth_warm_prompt, None);
    assert_eq!(shallow.measured_prompt, 5);
    assert_eq!(shallow.measured_gen, 0);
    assert_eq!(shallow.tokens, 4);
    assert_eq!(shallow.metric, MetalBenchMetric::Prompt);

    let deep = metal_bench_shape(4, 0, 4096, None);
    assert_eq!(deep.depth_warm_prompt, Some(4097));
    assert_eq!(deep.measured_prompt, 4101);
    assert_eq!(deep.measured_gen, 0);
    assert_eq!(deep.tokens, 4);
    assert_eq!(deep.metric, MetalBenchMetric::Prompt);
}

#[test]
fn metal_decode_and_turn_benches_preserve_depth_prefix() {
    let decode = metal_bench_shape(0, 128, 4096, None);
    assert_eq!(decode.depth_warm_prompt, Some(4097));
    assert_eq!(decode.measured_prompt, 4097);
    assert_eq!(decode.measured_gen, 128);
    assert_eq!(decode.tokens, 128);
    assert_eq!(decode.metric, MetalBenchMetric::Decode);

    let turn = metal_bench_shape(0, 0, 4096, Some((32, 16)));
    assert_eq!(turn.depth_warm_prompt, Some(4097));
    assert_eq!(turn.measured_prompt, 4128);
    assert_eq!(turn.measured_gen, 16);
    assert_eq!(turn.tokens, 48);
    assert_eq!(turn.metric, MetalBenchMetric::Turn);
}

/// `infr bench --json` must emit PARSEABLE JSON whose first key is `avg_ts`, in every
/// combination of the optional MTP and placement blocks.
///
/// This guards the exact failure that made `infr compare --sweep` print `ERR` for all 35 rows
/// at 68a74b2: `ModelBench::infr_json` runs `serde_json::from_slice` over the
/// child's WHOLE stdout and reads `[0]["avg_ts"]`, so anything that malforms this line — or
/// any diagnostic printed beside it — takes down every cell of a sweep at once, silently, as
/// a measurement failure rather than a crash. The stdout-purity half is enforced in `main`
/// (the subscriber is pinned to stderr); this is the shape half.
#[test]
fn bench_json_line_parses_and_leads_with_avg_ts() {
    let samples = [100.0_f64, 110.0, 120.0];
    let mtp = MtpBenchStats {
        n_gen: 128,
        ts: 150.0,
        alpha: 0.51,
        draft_pct: 30.0,
        verify_pct: 60.0,
        catchup_pct: 10.0,
    };
    let place = infr_llama::BenchPlacement {
        ubatch: 256,
        ubatch_pinned: true,
        kv_k: infr_core::DType::Q8_0,
        kv_v: infr_core::DType::F16,
        submit_cap: 112,
        experts_paged: 48,
        expert_layers: 48,
        rep_pause: std::time::Duration::ZERO,
    };
    let cpu = infr_llama::BenchDevice::cpu();
    let vk_dev = infr_llama::BenchDevice {
        index: Some(0),
        name: Some("AMD Radeon RX 7900 XTX".into()),
        vendor: Some("amd".into()),
        backend: "Vulkan",
        driver_name: Some("MESA_RADV".into()),
        driver_version: Some("0x6803001".into()),
        multi: None,
    };
    for (name, line, with_mtp) in [
        (
            "bare",
            bench_json_line(&samples, "llama-bench", None, None, &cpu),
            false,
        ),
        (
            "placement",
            bench_json_line(&samples, "llama-bench", None, Some(&place), &vk_dev),
            false,
        ),
        (
            "mtp",
            bench_json_line(&samples, "llama-bench", Some(&mtp), None, &cpu),
            true,
        ),
        (
            "both",
            bench_json_line(&samples, "llama-bench", Some(&mtp), Some(&place), &vk_dev),
            true,
        ),
    ] {
        assert!(
            line.starts_with("[{\"avg_ts\": "),
            "{name}: avg_ts must lead the object: {line}"
        );
        let v: serde_json::Value =
            serde_json::from_str(&line).unwrap_or_else(|e| panic!("{name}: {e}: {line}"));
        // The MTP block is all-or-nothing: a plain `infr bench` (no `--mtp`) never ran the arm, so
        // none of its fields may appear and the line matches a headless model's byte for byte.
        assert_eq!(
            line.contains("mtp_"),
            with_mtp,
            "{name}: MTP fields only with --mtp: {line}"
        );
        assert_eq!(
            v[0]["mtp_ts"].is_null(),
            !with_mtp,
            "{name}: mtp_ts only with --mtp: {line}"
        );
        assert_eq!(
            v[0]["alpha"].is_null(),
            !with_mtp,
            "{name}: alpha only with --mtp: {line}"
        );
        // Exactly what `ModelBench::infr_json` and `llama-bench -o json` readers do.
        assert_eq!(v[0]["avg_ts"].as_f64(), Some(110.0), "{name}");
        // The per-rep samples are carried, not just their mean (see docs/perf/benchmarking.md:
        // a single value hides the one leg in thirteen that was 8.9% low).
        assert_eq!(
            v[0]["reps_ts"].as_array().map(|a| a.len()),
            Some(3),
            "{name}: every rep is reported"
        );
        assert_eq!(
            v[0]["workload"].as_str(),
            Some("llama-bench"),
            "{name}: the workload is named"
        );
    }
    // A file workload's label is a path, quoted as JSON.
    let label = r#"text:C:\a "b".txt"#;
    let v: serde_json::Value =
        serde_json::from_str(&bench_json_line(&samples, label, None, None, &cpu)).unwrap();
    assert_eq!(v[0]["workload"].as_str(), Some(label));
    assert_eq!(v[0]["device"]["backend"].as_str(), Some("CPU"));
    assert!(v[0]["device"]["index"].is_null());
    assert!(v[0]["device"]["name"].is_null());
    assert!(v[0]["device"]["vendor"].is_null());
    assert!(v[0]["device"]["driver_name"].is_null());
    assert!(v[0]["device"]["driver_version"].is_null());
    // The placement block is what makes an archived number attributable after the fact.
    let v: serde_json::Value = serde_json::from_str(&bench_json_line(
        &samples,
        "text",
        Some(&mtp),
        Some(&place),
        &vk_dev,
    ))
    .unwrap();
    assert_eq!(v[0]["device"]["index"].as_u64(), Some(0));
    assert_eq!(
        v[0]["device"]["name"].as_str(),
        Some("AMD Radeon RX 7900 XTX")
    );
    assert_eq!(v[0]["device"]["vendor"].as_str(), Some("amd"));
    assert_eq!(v[0]["device"]["backend"].as_str(), Some("Vulkan"));
    assert_eq!(v[0]["device"]["driver_name"].as_str(), Some("MESA_RADV"));
    assert_eq!(v[0]["device"]["driver_version"].as_str(), Some("0x6803001"));
    assert_eq!(v[0]["ubatch"].as_u64(), Some(256));
    assert_eq!(v[0]["ubatch_pinned"].as_bool(), Some(true));
    assert_eq!(v[0]["kv_k"].as_str(), Some("q8_0"));
    assert_eq!(v[0]["kv_v"].as_str(), Some("f16"));
    assert!(v[0]["kv_q8"].is_null());
    assert_eq!(v[0]["submit_cap"].as_u64(), Some(112));
    // The expert placement rides the same block: a paged run must not read as a resident one.
    assert_eq!(v[0]["experts_paged"].as_u64(), Some(48));
    assert_eq!(v[0]["expert_layers"].as_u64(), Some(48));
    assert_eq!(v[0]["mtp_ts"].as_f64(), Some(150.0));
    // The MTP segment decodes its own sentence, whatever the baseline's workload.
    assert_eq!(v[0]["mtp_workload"].as_str(), Some(SENTENCE_WORKLOAD));
    // The CPU/Metal arms have no Vulkan placement: those keys must be ABSENT, not zeroed —
    // a `submit_cap: 0` there would read as "measured, unlimited" instead of "not applicable".
    let bare: serde_json::Value =
        serde_json::from_str(&bench_json_line(&samples, "text", None, None, &cpu)).unwrap();
    assert!(bare[0]["ubatch"].is_null());
    assert!(bare[0]["submit_cap"].is_null());
    // A Vulkan run of a DENSE model has a placement but no expert placement: those two keys
    // must be absent as well, so a reader cannot take a zeroed count for a measured one.
    let dense = infr_llama::BenchPlacement {
        experts_paged: 0,
        expert_layers: 0,
        ..place
    };
    let v: serde_json::Value = serde_json::from_str(&bench_json_line(
        &samples,
        "text",
        None,
        Some(&dense),
        &vk_dev,
    ))
    .unwrap();
    assert_eq!(v[0]["ubatch"].as_u64(), Some(256));
    assert!(v[0]["experts_paged"].is_null());
    assert!(v[0]["expert_layers"].is_null());
}

/// `--workload` names a known workload and nothing else, and a file is read when the
/// flag is parsed, so a bad one fails before a model loads.
#[test]
fn bench_workload_flag_parses_its_three_forms() {
    assert!(matches!(
        WorkloadArg::parse("llama-bench").unwrap(),
        WorkloadArg::LlamaBench
    ));
    let WorkloadArg::Text { label, text } = WorkloadArg::parse("text").unwrap() else {
        panic!("`text` is the built-in text");
    };
    assert_eq!(label, "text");
    assert_eq!(text, infr_llama::BENCH_TEXT_BUILTIN);
    let dir = std::env::temp_dir().join(format!("infr-bench-text-{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let file = dir.join("sample.txt");
    std::fs::write(&file, "fn main() {}\n").unwrap();
    let arg = format!("text:{}", file.display());
    let WorkloadArg::Text { label, text } = WorkloadArg::parse(&arg).unwrap() else {
        panic!("`text:FILE` is a text workload");
    };
    assert_eq!(label, arg);
    assert_eq!(text, "fn main() {}\n");
    std::fs::remove_file(&file).unwrap();
    std::fs::remove_dir(&dir).unwrap();
    for bad in ["", "text:", "random", "llama_bench"] {
        let err = WorkloadArg::parse(bad).err().expect(bad).to_string();
        assert!(err.contains("--workload takes"), "{bad}: {err}");
    }
    let missing = format!("text:{}", dir.join("missing.txt").display());
    assert!(WorkloadArg::parse(&missing).is_err());
}

/// The spread note is the anti-average: it must show the peak-to-peak range, and say nothing
/// at all when there is only one sample to report (`-r 1`).
#[test]
fn spread_note_reports_peak_to_peak_and_is_silent_on_one_sample() {
    // 90..110 around a mean of 100 is a 20% peak-to-peak spread.
    let s = spread_note(&[90.0, 100.0, 110.0], 100.0);
    assert!(s.contains("90.0-110.0"), "{s}");
    assert!(s.contains("spread 20.0%"), "{s}");
    assert_eq!(spread_note(&[100.0], 100.0), "");
    assert_eq!(spread_note(&[], 0.0), "");
}

/// The placement note must distinguish "the splitter never armed" from "it armed at N" —
/// they are different runs and an A/B across them is not a comparison — and must name an MoE
/// run's expert placement, which is what tells a paged run (several times slower) from a
/// resident one. A dense model has no expert count and gets no fragment.
#[test]
fn placement_note_distinguishes_unlimited_from_split() {
    let base = infr_llama::BenchPlacement {
        ubatch: 1024,
        ubatch_pinned: false,
        kv_k: infr_core::DType::F16,
        kv_v: infr_core::DType::F16,
        submit_cap: 0,
        experts_paged: 0,
        expert_layers: 0,
        rep_pause: std::time::Duration::ZERO,
    };
    let s = placement_note(Some(&base));
    assert_eq!(s, " [ubatch 1024, kv f16, submit unlimited]");
    let split = infr_llama::BenchPlacement {
        ubatch: 256,
        ubatch_pinned: true,
        kv_k: infr_core::DType::Q8_0,
        kv_v: infr_core::DType::Q8_0,
        submit_cap: 112,
        experts_paged: 48,
        expert_layers: 48,
        rep_pause: std::time::Duration::ZERO,
    };
    assert_eq!(
        placement_note(Some(&split)),
        " [ubatch 256 pinned, kv q8_0, submit split/112, experts paged 48/48]"
    );
    // Mixed K/V prints `k/v` so an asymmetric cache (e.g. explicit `--set kv.type_k=q8_0
    // --set kv.type_v=f16`) stays distinguishable from a symmetric one.
    let mixed = infr_llama::BenchPlacement {
        kv_k: infr_core::DType::Q8_0,
        kv_v: infr_core::DType::F16,
        ..base
    };
    assert_eq!(
        placement_note(Some(&mixed)),
        " [ubatch 1024, kv q8_0/f16, submit unlimited]"
    );
    // Non-f16/q8_0 formats use their canonical lowercase names too.
    let turbo = infr_llama::BenchPlacement {
        kv_k: infr_core::DType::Turbo3,
        kv_v: infr_core::DType::F32,
        ..base
    };
    assert_eq!(
        placement_note(Some(&turbo)),
        " [ubatch 1024, kv turbo3/f32, submit unlimited]"
    );
    // The fast path still labels itself, so an all-resident MoE run is distinguishable too.
    let resident = infr_llama::BenchPlacement {
        experts_paged: 0,
        ..split
    };
    assert_eq!(
        placement_note(Some(&resident)),
        " [ubatch 256 pinned, kv q8_0, submit split/112, experts paged 0/48]"
    );
    assert_eq!(placement_note(None), "");
}

/// Off macOS, asking for Metal is refused for what it is, not as a missing model.
#[cfg(not(target_os = "macos"))]
#[test]
fn metal_is_refused_before_the_model_is_looked_for() {
    let mut cfg = Config::default();
    cfg.device.dev = Some("metal".into());
    let err = cmd_bench(
        "",
        Some(1),
        Some(0),
        Some(0),
        None,
        1,
        999,
        false,
        None,
        0.0,
        false,
        &Arc::new(cfg),
    )
    .expect_err("no Metal here");
    assert!(err.to_string().contains("only available on macOS"), "{err}");
}

#[test]
fn sizes_past_any_context_are_refused() {
    let cfg = Arc::new(Config::default());
    let err = cmd_bench(
        "",
        Some(1),
        Some(1),
        Some(usize::MAX),
        None,
        1,
        0,
        false,
        None,
        0.0,
        false,
        &cfg,
    )
    .expect_err("the sizes overflow");
    assert!(err.to_string().contains("more tokens"), "{err}");
}

/// Only the Vulkan arm waits before a rep, so a pause anywhere else is refused, as a negative
/// one is everywhere.
#[test]
fn a_rep_pause_is_refused_where_nothing_would_wait() {
    let run = |ms: f64, ngl: usize| {
        let cfg = Arc::new(Config::default());
        cmd_bench(
            "",
            Some(1),
            Some(0),
            Some(0),
            None,
            1,
            ngl,
            false,
            None,
            ms,
            false,
            &cfg,
        )
        .unwrap_err()
        .to_string()
    };
    assert_eq!(run(5.0, 0), "`--rep-pause-ms` is for the Vulkan backend");
    assert_eq!(
        run(-1.0, 0),
        "`--rep-pause-ms` takes a time of zero or more milliseconds"
    );
}

/// `--mtp` is refused by name wherever the arm cannot run — `-n 0` (nothing to decode), `--pg`
/// (a combined turn with no MTP equivalent), the CPU reference backend (no MTP bench driver) and
/// a `[multi]` split (the driver is single-device) — never silently skipped.
#[test]
fn bench_mtp_is_refused_by_name_where_the_arm_cannot_run() {
    let cfg = Arc::new(Config::default());
    let err = cmd_bench(
        "",
        Some(1),
        Some(0),
        Some(0),
        None,
        1,
        999,
        false,
        None,
        0.0,
        true,
        &cfg,
    )
    .expect_err("-n 0 + --mtp must be refused")
    .to_string();
    assert!(err.contains("--mtp"), "{err}");
    assert!(err.contains("-n > 0"), "{err}");

    let err = cmd_bench(
        "",
        Some(0),
        Some(0),
        Some(0),
        Some("8,8".into()),
        1,
        999,
        false,
        None,
        0.0,
        true,
        &cfg,
    )
    .expect_err("--pg + --mtp must be refused")
    .to_string();
    assert!(err.contains("--mtp"), "{err}");
    assert!(err.contains("--pg"), "{err}");

    let err = cmd_bench(
        "",
        Some(1),
        Some(16),
        Some(0),
        None,
        1,
        0,
        false,
        None,
        0.0,
        true,
        &cfg,
    )
    .expect_err("-ngl 0 + --mtp must be refused")
    .to_string();
    assert!(err.contains("--mtp"), "{err}");
    assert!(err.contains("CPU reference backend"), "{err}");

    #[cfg(vulkan_backend)]
    {
        let mut cfg = Config::default();
        cfg.multi.pipeline = Some(vec![0, 1]);
        let err = cmd_bench(
            "",
            Some(1),
            Some(16),
            Some(0),
            None,
            1,
            999,
            false,
            None,
            0.0,
            true,
            &Arc::new(cfg),
        )
        .expect_err("multi + --mtp must be refused")
        .to_string();
        assert!(err.contains("--mtp"), "{err}");
        assert!(err.contains("one device"), "{err}");
    }
}

/// `--mtp` on a model whose GGUF ships no MTP head is refused by name, before any weight loads,
/// so a headless model never reaches `bench_mtp_tg`.
#[cfg(any(vulkan_backend, metal_backend))]
#[test]
fn bench_mtp_is_refused_for_a_model_with_no_mtp_head() {
    use infr_testkit::gguf::{Meta, SyntheticModel, TempGguf};
    let model = SyntheticModel {
        meta: vec![(
            "general.architecture".to_string(),
            Meta::Str("llama".to_string()),
        )],
        tensors: Vec::new(),
    };
    let gguf = TempGguf::write("bench-mtp-no-head", &model);
    let mut cfg = Config::default();
    cfg.device.dev = Some(if cfg!(vulkan_backend) {
        "Vulkan0".to_string()
    } else {
        "metal".to_string()
    });
    let err = cmd_bench(
        gguf.path().to_str().unwrap(),
        Some(1),
        Some(16),
        Some(0),
        None,
        1,
        999,
        false,
        None,
        0.0,
        true,
        &Arc::new(cfg),
    )
    .expect_err("a headless model has no MTP arm")
    .to_string();
    assert!(err.contains("--mtp"), "{err}");
    assert!(err.contains("MTP head"), "{err}");
}

/// `--mtp` is refused on a diffusion-gemma model by name, like `--rep-pause-ms`: that path
/// measures its own canvas decode and has no MTP arm to opt into.
#[cfg(any(vulkan_backend, metal_backend))]
#[test]
fn bench_mtp_does_not_apply_to_diffusion_gemma() {
    use infr_testkit::gguf::{Meta, SyntheticModel, TempGguf};
    let model = SyntheticModel {
        meta: vec![(
            "general.architecture".to_string(),
            Meta::Str("diffusion-gemma".to_string()),
        )],
        tensors: Vec::new(),
    };
    let gguf = TempGguf::write("bench-mtp-dg", &model);
    let mut cfg = Config::default();
    cfg.device.dev = Some(if cfg!(vulkan_backend) {
        "Vulkan0".to_string()
    } else {
        "metal".to_string()
    });
    let err = cmd_bench(
        gguf.path().to_str().unwrap(),
        Some(4),
        Some(4),
        Some(0),
        None,
        1,
        999,
        false,
        None,
        0.0,
        true,
        &Arc::new(cfg),
    )
    .expect_err("diffusion-gemma + --mtp must be refused")
    .to_string();
    assert_eq!(err, "`--mtp` does not apply to diffusion-gemma");
}

/// A figure taken with a pause before each rep says so, in both shapes of the result line.
#[test]
fn a_rep_pause_is_on_the_result_line_and_in_its_json() {
    let place = infr_llama::BenchPlacement {
        ubatch: 1024,
        ubatch_pinned: false,
        kv_k: infr_core::DType::F16,
        kv_v: infr_core::DType::F16,
        submit_cap: 0,
        experts_paged: 0,
        expert_layers: 0,
        rep_pause: std::time::Duration::from_micros(21_500),
    };
    assert_eq!(
        placement_note(Some(&place)),
        " [ubatch 1024, kv f16, submit unlimited, rep pause 21.5 ms]"
    );
    let cpu = infr_llama::BenchDevice::cpu();
    let line = bench_json_line(&[1.0], "llama-bench", None, Some(&place), &cpu);
    let v: serde_json::Value = serde_json::from_str(&line).unwrap();
    assert_eq!(v[0]["rep_pause_ms"].as_f64(), Some(21.5));
    let none = infr_llama::BenchPlacement {
        rep_pause: std::time::Duration::ZERO,
        ..place
    };
    let line = bench_json_line(&[1.0], "llama-bench", None, Some(&none), &cpu);
    assert!(!line.contains("rep_pause_ms"), "{line}");
    assert_eq!(
        rep_pause_from_ms(21.5).unwrap(),
        std::time::Duration::from_micros(21_500)
    );
}

/// Multi-GPU bench runs serialize `"multi"` inside `"device"` while keeping `avg_ts` first and
/// omitting `"multi"` on single-device runs.
#[test]
fn multi_gpu_bench_json_and_tag_report_mode_devices_and_p2p() {
    let multi = infr_llama::BenchMulti {
        mode: infr_llama::BenchMultiMode::TensorParallel,
        devices: vec![0, 1],
        p2p: false,
    };
    assert_eq!(
        multi.bench_tag(),
        " [tensor_parallel Vulkan0,Vulkan1, p2p=off]"
    );
    let dev = infr_llama::BenchDevice {
        index: None,
        name: Some("Intel Arc A770 + Intel Arc A770".into()),
        vendor: Some("intel".into()),
        backend: "Vulkan",
        driver_name: Some("MESA_ANV".into()),
        driver_version: Some("0x1".into()),
        multi: Some(multi),
    };
    let line = bench_json_line(&[80.0, 90.0], "llama-bench", None, None, &dev);
    assert!(line.starts_with("[{\"avg_ts\": "), "{line}");
    let v: serde_json::Value = serde_json::from_str(&line).unwrap();
    assert_eq!(v[0]["avg_ts"].as_f64(), Some(85.0));
    assert!(v[0]["device"]["index"].is_null());
    assert_eq!(
        v[0]["device"]["name"].as_str(),
        Some("Intel Arc A770 + Intel Arc A770")
    );
    assert_eq!(
        v[0]["device"]["multi"]["mode"].as_str(),
        Some("tensor_parallel")
    );
    assert_eq!(
        v[0]["device"]["multi"]["devices"],
        serde_json::json!([0, 1])
    );
    assert_eq!(v[0]["device"]["multi"]["p2p"].as_bool(), Some(false));

    let single = infr_llama::BenchDevice::cpu();
    let single_line = bench_json_line(&[10.0], "llama-bench", None, None, &single);
    let sv: serde_json::Value = serde_json::from_str(&single_line).unwrap();
    assert!(sv[0]["device"]["multi"].is_null());
}

/// `[multi]` splits are Vulkan-only and must be refused cleanly when combined with `--dev cpu`,
/// `-ngl 0`, or `--dev metal`, before any model file is looked for.
#[cfg(vulkan_backend)]
#[test]
fn multi_gpu_is_refused_with_cpu_ngl0_or_metal() {
    type SetMulti = fn(&mut Config);
    let modes: [(&str, SetMulti); 3] = [
        ("INFR_PIPELINE", |c| c.multi.pipeline = Some(vec![0, 1])),
        ("INFR_TENSOR_PARALLEL", |c| {
            c.multi.tensor_parallel = Some(vec![0, 1])
        }),
        ("INFR_EXPERT_PARALLEL", |c| {
            c.multi.expert_parallel = Some(vec![0, 1])
        }),
    ];
    for (var, set_multi) in modes {
        // `--dev cpu`
        let mut cfg = Config::default();
        cfg.device.dev = Some("cpu".into());
        set_multi(&mut cfg);
        let err = cmd_bench(
            "",
            Some(1),
            Some(0),
            Some(0),
            None,
            1,
            999,
            false,
            None,
            0.0,
            false,
            &Arc::new(cfg),
        )
        .expect_err("cpu + multi must be refused")
        .to_string();
        assert!(err.contains(var), "{var} + cpu: {err}");
        assert!(err.contains("not compatible"), "{var} + cpu: {err}");

        // `-ngl 0`
        let mut cfg = Config::default();
        set_multi(&mut cfg);
        let err = cmd_bench(
            "",
            Some(1),
            Some(0),
            Some(0),
            None,
            1,
            0,
            false,
            None,
            0.0,
            false,
            &Arc::new(cfg),
        )
        .expect_err("-ngl 0 + multi must be refused")
        .to_string();
        assert!(err.contains(var), "{var} + -ngl 0: {err}");
        assert!(err.contains("not compatible"), "{var} + -ngl 0: {err}");

        // `--dev metal`
        let mut cfg = Config::default();
        cfg.device.dev = Some("metal".into());
        set_multi(&mut cfg);
        let err = cmd_bench(
            "",
            Some(1),
            Some(0),
            Some(0),
            None,
            1,
            999,
            false,
            None,
            0.0,
            false,
            &Arc::new(cfg),
        )
        .expect_err("metal + multi must be refused")
        .to_string();
        assert!(err.contains(var), "{var} + metal: {err}");
        assert!(err.contains("not compatible"), "{var} + metal: {err}");
    }
}

/// Without Vulkan (macOS or CPU-only build), `[multi]` is refused as Vulkan-unavailable before
/// looking for a model.
#[cfg(not(vulkan_backend))]
#[test]
fn multi_gpu_is_refused_without_vulkan() {
    let mut cfg = Config::default();
    cfg.multi.pipeline = Some(vec![0, 1]);
    let err = cmd_bench(
        "",
        Some(1),
        Some(0),
        Some(0),
        None,
        1,
        999,
        false,
        None,
        0.0,
        false,
        &Arc::new(cfg),
    )
    .expect_err("multi without Vulkan must be refused")
    .to_string();
    assert_eq!(err, vulkan_unavailable().to_string());
}

/// `[multi]` splits do not support diffusion models and must refuse them cleanly.
#[cfg(vulkan_backend)]
#[test]
fn multi_gpu_is_refused_for_diffusion_gemma_model() {
    use infr_testkit::gguf::{Meta, SyntheticModel, TempGguf};
    let model = SyntheticModel {
        meta: vec![(
            "general.architecture".to_string(),
            Meta::Str("diffusion-gemma".to_string()),
        )],
        tensors: Vec::new(),
    };
    let gguf = TempGguf::write("bench-multi-dg", &model);
    let mut cfg = Config::default();
    cfg.multi.pipeline = Some(vec![0, 1]);
    let err = cmd_bench(
        gguf.path().to_str().unwrap(),
        Some(4),
        Some(0),
        Some(0),
        None,
        1,
        999,
        false,
        None,
        0.0,
        false,
        &Arc::new(cfg),
    )
    .expect_err("diffusion + multi must be refused")
    .to_string();
    assert!(err.contains("INFR_PIPELINE"), "{err}");
    assert!(err.contains("not compatible"), "{err}");
}

/// A one-layer diffusion-gemma model over `tokens` (GPT-2 tokenizer, id `eos` its end token) with
/// an 8-token canvas.
fn tiny_diffusion_gemma(
    name: &str,
    tokens: Vec<String>,
    max_ctx: usize,
    extra_meta: Vec<(String, infr_testkit::gguf::Meta)>,
    eos: u32,
) -> infr_testkit::gguf::TempGguf {
    use infr_testkit::gguf::{Fill, Meta, SyntheticModel, TempGguf, TensorSpec};

    const NE: usize = 64;
    const NFF: usize = 96;
    const CANVAS: usize = 8;
    let vocab = tokens.len();

    let k = |key: &str| format!("diffusion-gemma.{key}");
    let u = |key: &str, v: usize| (k(key), Meta::U32(v as u32));
    let meta: Vec<(String, Meta)> = vec![
        (
            "general.architecture".to_string(),
            Meta::Str("diffusion-gemma".into()),
        ),
        u("block_count", 1),
        u("context_length", max_ctx),
        u("embedding_length", NE),
        u("feed_forward_length", NFF),
        u("attention.head_count", 4),
        u("attention.head_count_kv", 2),
        u("attention.key_length", 32),
        u("attention.value_length", 32),
        u("attention.key_length_swa", 16),
        u("attention.value_length_swa", 16),
        u("rope.dimension_count", 32),
        u("rope.dimension_count_swa", 16),
        (k("rope.freq_base"), Meta::F32(1.0e6)),
        (k("rope.freq_base_swa"), Meta::F32(1.0e4)),
        (k("attention.layer_norm_rms_epsilon"), Meta::F32(1.0e-6)),
        u("attention.sliding_window", 4),
        (
            k("attention.sliding_window_pattern"),
            Meta::BoolArr(vec![true]),
        ),
        ("tokenizer.ggml.model".to_string(), Meta::Str("gpt2".into())),
        ("tokenizer.ggml.tokens".to_string(), Meta::StrArr(tokens)),
        (
            "tokenizer.ggml.merges".to_string(),
            Meta::StrArr(Vec::new()),
        ),
        ("tokenizer.ggml.eos_token_id".to_string(), Meta::U32(eos)),
        (
            "diffusion.canvas_length".to_string(),
            Meta::U32(CANVAS as u32),
        ),
        u("expert_count", 4),
        u("expert_used_count", 2),
        u("expert_feed_forward_length", 32),
    ];
    let meta = meta.into_iter().chain(extra_meta).collect();
    let t = |n: String, s: Vec<usize>, f: Fill| TensorSpec::new(n, s, f);
    let embd = TensorSpec::new("v", vec![NE, vocab], Fill::Rand(0.5)).values();
    let rope: Vec<f32> = (0..16).map(|p| if p < 8 { 1.0 } else { 1.0e30 }).collect();
    let w = |name: &str| format!("blk.0.{name}.weight");
    let mut tensors = vec![
        t(
            "token_embd.weight".into(),
            vec![NE, vocab],
            Fill::ExactF16(embd),
        ),
        t("output_norm.weight".into(), vec![NE], Fill::Gain),
        t("rope_freqs.weight".into(), vec![16], Fill::Exact(rope)),
        t("self_cond_pre_norm.weight".into(), vec![NE], Fill::Gain),
        t(
            "self_cond_gate.weight".into(),
            vec![NE, NFF],
            Fill::Rand(0.2),
        ),
        t("self_cond_up.weight".into(), vec![NE, NFF], Fill::Rand(0.2)),
        t(
            "self_cond_down.weight".into(),
            vec![NFF, NE],
            Fill::Rand(0.2),
        ),
    ];
    for n in [
        "attn_norm",
        "ffn_norm",
        "post_attention_norm",
        "post_ffw_norm",
        "post_ffw_norm_1",
        "pre_ffw_norm_2",
        "post_ffw_norm_2",
    ] {
        tensors.push(t(w(n), vec![NE], Fill::Gain));
    }
    tensors.extend([
        t(w("attn_q"), vec![NE, 4 * 16], Fill::Rand(0.3)),
        t(w("attn_k"), vec![NE, 2 * 16], Fill::Rand(0.3)),
        t(w("attn_v"), vec![NE, 2 * 16], Fill::Rand(0.3)),
        t(w("attn_q_norm"), vec![16], Fill::Gain),
        t(w("attn_k_norm"), vec![16], Fill::Gain),
        t(w("attn_output"), vec![4 * 16, NE], Fill::Rand(0.2)),
        t(w("ffn_gate"), vec![NE, NFF], Fill::Rand(0.2)),
        t(w("ffn_up"), vec![NE, NFF], Fill::Rand(0.2)),
        t(w("ffn_down"), vec![NFF, NE], Fill::Rand(0.2)),
        t(w("layer_output_scale"), vec![1], Fill::Exact(vec![0.5])),
        t(w("ffn_gate_inp"), vec![NE, 4], Fill::Rand(0.3)),
        t(w("ffn_gate_up_exps"), vec![NE, 64, 4], Fill::Rand(0.3)),
        t(w("ffn_down_exps"), vec![32, NE, 4], Fill::Rand(0.3)),
        t("blk.0.ffn_down_exps.scale".into(), vec![4], Fill::Gain),
        t("blk.0.ffn_gate_inp.scale".into(), vec![NE], Fill::Gain),
    ]);
    TempGguf::write(name, &SyntheticModel { meta, tensors })
}

/// [`dg_bench_run`] reuses one persistent `DiffusionGemmaSession` across multiple reps for both
/// prefill-only (`n_gen = 0`) and decode (`n_gen > 0`, `depth > 0`) runs.
#[test]
fn dg_bench_run_reuses_session_across_multiple_reps() {
    // Include GPT-2 byte tokens for space ('Ġ') and printable ASCII (0x21..=0x7e) so
    // `MTP_SENTENCE` encodes cleanly.
    let mut tokens: Vec<String> = vec!["\u{0120}".to_string()];
    tokens.extend((0x21u8..=0x7e).map(|b| (b as char).to_string()));
    let gguf = tiny_diffusion_gemma("bench-dg-reuse", tokens, 128, Vec::new(), 2);
    let cfg = Arc::new(Config::default());

    let pp_res = dg_bench_run(gguf.path(), None, 4, 0, 0, 2, None, true, false, &cfg)
        .expect("dg_bench_run pp-only");
    assert_eq!(pp_res.gen_ts, 0.0);
    assert_eq!(pp_res.steps, 0.0);
    assert_eq!(
        pp_res.setup_secs, 0.0,
        "-n 0 never denoises, so it has no denoise setup"
    );

    let gen_res = dg_bench_run(gguf.path(), None, 4, 4, 2, 2, None, true, false, &cfg)
        .expect("dg_bench_run decode with depth");
    assert!(gen_res.gen_ts > 0.0);
    assert!(gen_res.parallel_ts > 0.0);
    assert!(gen_res.steps >= 1.0);

    // A one-rep run times the same per-rep step count and also reports a measured setup: the
    // setup is assigned once before the rep loop (`dg_bench_run`), and the rates are averages
    // over reps either way. The "paid once per session" property itself is structural and its
    // no-rebuild observable is covered by the `denoise_plan_builds` counter tests in infr-llama;
    // a wall-clock comparison across rep counts would be both vacuous and flaky on this tiny
    // model.
    let one = dg_bench_run(gguf.path(), None, 4, 4, 2, 1, None, true, false, &cfg)
        .expect("dg_bench_run decode, one rep");
    assert!(one.gen_ts > 0.0 && one.parallel_ts > 0.0);
    assert_eq!(
        one.steps, gen_res.steps,
        "step count is per rep, not per run"
    );
    assert!(
        one.setup_secs > 0.0 && gen_res.setup_secs > 0.0,
        "both runs report their measured setup (1 rep {}s, 2 reps {}s)",
        one.setup_secs,
        gen_res.setup_secs
    );
}

/// Every byte as a GPT-2 token, so any text encodes.
fn gpt2_byte_tokens() -> Vec<String> {
    let mut unprintable = 0;
    (0u32..256)
        .map(|b| {
            let c = if matches!(b, 33..=126 | 161..=172 | 174..=255) {
                b
            } else {
                unprintable += 1;
                255 + unprintable
            };
            char::from_u32(c).unwrap().to_string()
        })
        .collect()
}

/// [`tiny_diffusion_gemma`] with a byte tokenizer, a chat template and `eos` as its end token.
fn tiny_chat_diffusion_gemma(name: &str, eos: u32) -> infr_testkit::gguf::TempGguf {
    use infr_testkit::gguf::Meta;
    tiny_diffusion_gemma(
        name,
        gpt2_byte_tokens(),
        2048,
        vec![
            ("tokenizer.ggml.bos_token_id".to_string(), Meta::U32(1)),
            (
                "tokenizer.chat_template".to_string(),
                Meta::Str(
                    "{% for m in messages %}<{{ m['role'] }}>{{ m['content'] }}{% endfor %}<model>"
                        .into(),
                ),
            ),
        ],
        eos,
    )
}

/// The tokens [`tiny_chat_diffusion_gemma`]'s template makes of `prompt`: one per byte.
fn rendered_tokens(prompt: infr_llama::BenchPrompt) -> usize {
    "<user>".len() + prompt.text().len() + "<model>".len()
}

/// The chat-prompt bench runs on the synthetic model: each line feeds its templated prompt, and
/// sharing one loaded model and session changes no line's work.
#[test]
fn the_chat_prompt_bench_shares_one_session_without_changing_a_lines_work() {
    use infr_llama::BenchPrompt;

    let gguf = tiny_chat_diffusion_gemma("bench-dg-prompts", 2);
    let mut cfg = Config::default();
    cfg.sampling.ignore_eos = true;
    let cfg = Arc::new(cfg);
    let run = |prompts: Vec<BenchPrompt>, worst_case| {
        let plan = DgPlan::Prompts {
            prompts,
            worst_case,
        };
        dg_bench_jobs(
            gguf.path(),
            None,
            &dg_jobs(&plan, 2, &cfg),
            true,
            false,
            &cfg,
        )
        .expect("the chat-prompt bench")
    };

    let set = run(vec![BenchPrompt::Coding, BenchPrompt::Question], true);
    assert_eq!(set.len(), 3);
    for r in &set {
        assert!(r.steps_min >= 1 && r.steps_min <= r.steps_max);
        assert!(r.setup_secs > 0.0);
    }
    assert_eq!(set[0].last_np, rendered_tokens(BenchPrompt::Coding));
    assert_eq!(set[1].last_np, rendered_tokens(BenchPrompt::Question));
    assert_eq!(set[2].last_np, 1, "the worst case is a one-token prompt");

    let work = |r: &DgBenchResult| (r.last_np, r.replies.clone(), r.steps_min, r.steps_max);
    let alone = run(vec![BenchPrompt::Question], false);
    assert_eq!(work(&set[1]), work(&alone[0]));
    let sized = dg_bench_run(gguf.path(), None, 0, 128, 0, 2, None, true, false, &cfg)
        .expect("-p 0 -n 128");
    assert_eq!(work(&set[2]), work(&sized));
}

/// A run per seed draws with that seed, and the decode rates divide by the tokens and the steps
/// of the run.
#[test]
fn a_two_seed_line_is_its_two_seeds_runs() {
    use infr_llama::BenchPrompt;

    let gguf = tiny_chat_diffusion_gemma("bench-dg-seeds", 2);
    let cfg = Arc::new(Config::default());
    let plan = DgPlan::Prompts {
        prompts: vec![BenchPrompt::Coding],
        worst_case: false,
    };
    let mut jobs = dg_jobs(&plan, 2, &cfg);
    jobs.extend(dg_jobs(&plan, 1, &cfg));
    let mut second = dg_jobs(&plan, 1, &cfg);
    second[0].seeds = vec![43];
    jobs.extend(second);
    let results =
        dg_bench_jobs(gguf.path(), None, &jobs, true, false, &cfg).expect("the chat-prompt bench");
    let [both, first, second] = &results[..] else {
        panic!("one result per job");
    };

    assert_ne!(
        first.replies, second.replies,
        "seeds 42 and 43 must differ on this model, or the comparison below proves nothing"
    );
    assert_eq!(
        both.replies,
        [first.replies[0].clone(), second.replies[0].clone()]
    );
    assert_eq!(both.steps, (first.steps + second.steps) / 2.0);

    // One run: both rates are over the same seconds, and the canvas is 8 tokens.
    let kept = first.replies[0].len();
    assert!(kept > 0, "a reply to divide by");
    let want = 8.0 * first.steps / kept as f64;
    let got = first.parallel_ts / first.gen_ts;
    assert!((got / want - 1.0).abs() < 1e-9, "{got} != {want}");
}

/// A chat prompt's reply ends where the model ends it, whatever `sampling.ignore_eos` says.
#[test]
fn a_chat_prompt_reply_stops_at_the_end_token_a_bench_otherwise_ignores() {
    use infr_llama::BenchPrompt;

    let mut cfg = Config::default();
    cfg.sampling.ignore_eos = true;
    let cfg = Arc::new(cfg);
    let reply = |name: &str, eos: u32| {
        let gguf = tiny_chat_diffusion_gemma(name, eos);
        let plan = DgPlan::Prompts {
            prompts: vec![BenchPrompt::Coding],
            worst_case: false,
        };
        dg_bench_jobs(
            gguf.path(),
            None,
            &dg_jobs(&plan, 1, &cfg),
            true,
            false,
            &cfg,
        )
        .expect("the chat-prompt bench")[0]
            .replies[0]
            .clone()
    };

    let full = reply("bench-dg-eos-unseen", 2);
    let first = *full.first().expect("a reply to cut");
    // The same weights, with the reply's first token declared the end token.
    assert_eq!(reply("bench-dg-eos-first", first), Vec::<u32>::new());
}

/// The chat prompts are the diffusion bench's: another model refuses them by name.
#[test]
fn a_prompt_workload_is_refused_for_an_autoregressive_model() {
    use infr_testkit::gguf::{Meta, SyntheticModel, TempGguf};
    let model = SyntheticModel {
        meta: vec![(
            "general.architecture".to_string(),
            Meta::Str("llama".to_string()),
        )],
        tensors: Vec::new(),
    };
    let gguf = TempGguf::write("bench-prompt-llama", &model);
    let err = cmd_bench(
        gguf.path().to_str().unwrap(),
        None,
        None,
        None,
        None,
        1,
        0,
        false,
        Some("prompt:coding".into()),
        0.0,
        false,
        &Arc::new(Config::default()),
    )
    .expect_err("a chat prompt on a llama model")
    .to_string();
    assert!(err.contains("prompt:coding"), "{err}");
    assert!(err.contains("diffusion-gemma"), "{err}");
}
