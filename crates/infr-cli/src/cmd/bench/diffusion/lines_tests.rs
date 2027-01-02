use super::*;
use crate::cli::{Cli, Cmd};

const PROMPTS: [BenchPrompt; 3] = [
    BenchPrompt::Coding,
    BenchPrompt::Question,
    BenchPrompt::Document,
];

/// The config `infr bench` resolves: `cli_flag_layer` pins `sampling.ignore_eos`.
fn bench_config() -> Config {
    let mut cfg = Config::default();
    cfg.sampling.ignore_eos = true;
    cfg
}

fn result() -> DgBenchResult {
    DgBenchResult {
        pp_ts: 1400.04,
        gen_ts: 123.44,
        parallel_ts: 900.05,
        steps: 46.0,
        steps_min: 44,
        steps_max: 48,
        tokens: 411.6,
        setup_secs: 1.234,
        last_np: 55,
        last_ng: 400,
        replies: Vec::new(),
        device: infr_llama::BenchDevice::cpu(),
    }
}

/// A `bench` command line's sizes as the parser hands them on.
fn parsed_sizes(flags: &[&str]) -> (Option<usize>, Option<usize>, Option<usize>) {
    let cli = Cli::try_parse_from(["infr", "bench", "m"].iter().chain(flags)).unwrap();
    match cli.cmd {
        Some(Cmd::Bench {
            n_prompt,
            n_gen,
            depth,
            ..
        }) => (n_prompt, n_gen, depth),
        _ => panic!("not a bench command"),
    }
}

#[test]
fn a_bench_without_sizes_runs_the_chat_prompts_and_the_worst_case() {
    let (p, n, d) = parsed_sizes(&[]);
    assert_eq!(
        dg_plan(p, n, d, false, None).unwrap(),
        DgPlan::Prompts {
            prompts: PROMPTS.to_vec(),
            worst_case: true,
        }
    );
}

#[test]
fn any_given_size_keeps_its_shape_even_at_the_default_value() {
    let sizes = |n_prompt, n_gen, depth| DgPlan::Sizes {
        n_prompt,
        n_gen,
        depth,
    };
    for (flags, want) in [
        (["-p", "512"], sizes(512, 0, 0)),
        (["-n", "0"], sizes(512, 0, 0)),
        (["-d", "0"], sizes(512, 0, 0)),
        (["-n", "128"], sizes(512, 128, 0)),
        (["-p", "0"], sizes(0, 0, 0)),
    ] {
        let (p, n, d) = parsed_sizes(&flags);
        assert_eq!(dg_plan(p, n, d, false, None).unwrap(), want, "{flags:?}");
    }
}

#[test]
fn a_prompt_workload_runs_that_prompt_alone() {
    let workload = WorkloadArg::parse("prompt:document").unwrap();
    assert_eq!(
        dg_plan(None, None, None, false, Some(&workload)).unwrap(),
        DgPlan::Prompts {
            prompts: vec![BenchPrompt::Document],
            worst_case: false,
        }
    );
    let sized = dg_plan(Some(4), None, None, false, Some(&workload))
        .unwrap_err()
        .to_string();
    assert!(sized.contains("takes no -p, -n or -d"), "{sized}");
    assert!(WorkloadArg::parse("prompt:essay").is_err());
}

#[test]
fn a_diffusion_bench_refuses_the_autoregressive_workloads_and_turns() {
    for name in ["llama-bench", "text"] {
        let workload = WorkloadArg::parse(name).unwrap();
        let err = dg_plan(None, None, None, false, Some(&workload))
            .unwrap_err()
            .to_string();
        assert!(err.contains("prompt:NAME"), "{name}: {err}");
    }
    let err = dg_plan(None, None, None, true, None)
        .unwrap_err()
        .to_string();
    assert!(err.contains("--pg"), "{err}");
}

#[test]
fn a_prompt_run_ends_at_the_models_end_token_and_takes_a_seed_per_rep() {
    let plan = DgPlan::Prompts {
        prompts: PROMPTS.to_vec(),
        worst_case: false,
    };
    for job in dg_jobs(&plan, 3, &bench_config()) {
        assert!(job.stop_at_eos);
        assert!(job.multi_block, "a reply of two blocks warms the second");
        assert_eq!(job.n_gen, 512);
        assert_eq!(job.seeds, [42, 43, 44]);
        assert!(matches!(job.input, DgInput::Chat(_)));
    }
    assert_eq!(dg_jobs(&plan, 1, &bench_config())[0].seeds, [42]);
}

#[test]
fn the_worst_case_line_is_the_work_of_p0_n128() {
    let cfg = bench_config();
    let explicit = dg_jobs(
        &DgPlan::Sizes {
            n_prompt: 0,
            n_gen: 128,
            depth: 0,
        },
        3,
        &cfg,
    );
    let set = dg_jobs(
        &DgPlan::Prompts {
            prompts: Vec::new(),
            worst_case: true,
        },
        3,
        &cfg,
    );
    let work = |job: &DgJob| {
        let DgInput::Sentence { n_prompt, depth } = job.input else {
            panic!("the repeated sentence, with no chat template");
        };
        (
            n_prompt,
            depth,
            job.n_gen,
            job.stop_at_eos,
            job.seeds.clone(),
            job.multi_block,
        )
    };
    assert_eq!(work(&set[0]), work(&explicit[0]));
    assert_eq!(work(&set[0]), (0, 0, 128, false, vec![42; 3], false));
}

/// A configured seed moves a run with sizes only: the prompt runs and the worst case keep theirs,
/// so their figures compare across machines whatever each has configured.
#[test]
fn only_a_run_with_sizes_follows_the_configured_seed() {
    let mut cfg = bench_config();
    cfg.sampling.seed = Some(7);
    let set = DgPlan::Prompts {
        prompts: PROMPTS.to_vec(),
        worst_case: true,
    };
    let jobs = dg_jobs(&set, 2, &cfg);
    for job in &jobs[..3] {
        assert_eq!(job.seeds, [42, 43]);
    }
    assert_eq!(jobs[3].seeds, [42, 42]);
    let sized = DgPlan::Sizes {
        n_prompt: 0,
        n_gen: 128,
        depth: 0,
    };
    assert_eq!(dg_jobs(&sized, 2, &cfg)[0].seeds, [7, 7]);
}

/// A prefill-only run denoises nothing, so its object has no step or decode field.
#[test]
fn a_prefill_only_object_has_no_decode_fields() {
    let prefill = DgJob::sized(
        DgInput::Sentence {
            n_prompt: 4,
            depth: 0,
        },
        0,
        3,
        &bench_config(),
    );
    let v: serde_json::Value = serde_json::from_str(&dg_json_object(&prefill, &result())).unwrap();
    let mut keys: Vec<&str> = v.as_object().unwrap().keys().map(String::as_str).collect();
    keys.sort_unstable();
    assert_eq!(keys, ["avg_ts", "device", "setup_secs", "workload"]);
}

/// The sized line is the one recorded figures were read from; the others add their name and the
/// range of their steps.
#[test]
fn each_line_names_its_run() {
    let cfg = bench_config();
    let sized = DgJob::sized(
        DgInput::Sentence {
            n_prompt: 0,
            depth: 0,
        },
        128,
        3,
        &cfg,
    );
    assert_eq!(
        dg_line_text(&sized, &result(), " [metal]"),
        "pp55: 1400.0 t/s | gen400: 123.4 t/s (end-to-end) | 46.0 steps | in-step parallel \
         900.0 t/s | setup 1.23s [metal]  (3 reps) [workload sentence]"
    );
    assert_eq!(
        dg_line_text(&DgJob::prompt(BenchPrompt::Coding, 3), &result(), ""),
        "coding (main figure): pp55: 1400.0 t/s | gen412: 123.4 t/s (end-to-end) | 46.0 steps \
         (44-48) | in-step parallel 900.0 t/s | setup 1.23s  (3 seeds) [workload prompt:coding]"
    );
    assert_eq!(
        dg_line_text(&DgJob::worst_case(3), &result(), ""),
        "worst case (near-empty prompt): pp55: 1400.0 t/s | gen412: 123.4 t/s (end-to-end) | \
         46.0 steps (44-48) | in-step parallel 900.0 t/s | setup 1.23s  (3 reps) [workload \
         sentence]"
    );
    let prefill = DgJob::sized(
        DgInput::Sentence {
            n_prompt: 4,
            depth: 0,
        },
        0,
        3,
        &cfg,
    );
    assert_eq!(
        dg_line_text(&prefill, &result(), ""),
        "pp55: 1400.0 t/s | setup 1.23s  (3 reps) [workload sentence]"
    );
}

#[test]
fn json_objects_lead_with_avg_ts_and_carry_the_line() {
    let cfg = bench_config();
    let sized = DgJob::sized(
        DgInput::Sentence {
            n_prompt: 0,
            depth: 0,
        },
        128,
        3,
        &cfg,
    );
    let coding = DgJob::prompt(BenchPrompt::Coding, 2);
    let worst = DgJob::worst_case(1);
    for (job, prompt, main, workload) in [
        (&sized, None, None, "sentence"),
        (&coding, Some("coding"), Some(true), "prompt:coding"),
        (&worst, Some("worst-case"), Some(false), "sentence"),
    ] {
        let text = dg_json_object(job, &result());
        assert!(text.starts_with("{\"avg_ts\": 123.44, "), "{text}");
        let v: serde_json::Value = serde_json::from_str(&text).unwrap();
        assert_eq!(v["setup_secs"].as_f64(), Some(1.23));
        assert_eq!(v["workload"], workload);
        assert_eq!(v["device"]["backend"], "CPU");
        assert_eq!(v["prompt"].as_str(), prompt);
        assert_eq!(v["main"].as_bool(), main);
        assert_eq!(v["n_prompt"].as_u64(), Some(55));
        assert_eq!(v["n_gen"].as_f64(), Some(411.6));
        assert_eq!(v["max_gen"].as_u64(), Some(job.n_gen as u64));
        assert_eq!(v["pp_ts"].as_f64(), Some(1400.04));
        assert_eq!(v["steps"].as_f64(), Some(46.0));
        assert_eq!(v["steps_min"].as_u64(), Some(44));
        assert_eq!(v["steps_max"].as_u64(), Some(48));
        assert_eq!(v["parallel_ts"].as_f64(), Some(900.05));
        assert_eq!(v["seeds"], serde_json::Value::from(job.seeds.clone()));
    }
}

#[test]
fn the_json_output_is_one_array_with_the_main_figure_first_and_the_worst_case_last() {
    let plan = DgPlan::Prompts {
        prompts: PROMPTS.to_vec(),
        worst_case: true,
    };
    let jobs = dg_jobs(&plan, 2, &bench_config());
    let results: Vec<DgBenchResult> = jobs.iter().map(|_| result()).collect();
    let v: serde_json::Value = serde_json::from_str(&dg_json(&jobs, &results)).unwrap();
    let lines: Vec<(&str, bool)> = v
        .as_array()
        .unwrap()
        .iter()
        .map(|o| (o["prompt"].as_str().unwrap(), o["main"].as_bool().unwrap()))
        .collect();
    assert_eq!(
        lines,
        [
            ("coding", true),
            ("question", false),
            ("document", false),
            ("worst-case", false),
        ]
    );
}
