//! What a diffusion-gemma bench runs, and how each of its result lines reads.

use infr_llama::BenchPrompt;

use super::super::report::{bench_device_json, workload_note};
use super::super::*;
use super::DgBenchResult;

/// The seed of the step draws where none is configured, and the first of the prompt runs'.
const DG_SEED: u64 = 42;
/// The longest reply of a chat-prompt run; the model ends most before it.
const PROMPT_REPLY_MAX: usize = 512;
/// The decode of the worst-case line, as `-p 0 -n 128` asks for it.
const WORST_CASE_GEN: usize = 128;

/// The prompt a run feeds.
pub(in super::super) enum DgInput {
    /// [`MTP_SENTENCE`] repeated: `n_prompt` timed tokens on top of `depth` untimed ones.
    Sentence { n_prompt: usize, depth: usize },
    /// One user turn, through the model's chat template.
    Chat(std::borrow::Cow<'static, str>),
}

/// Which result line a job is.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum DgLine {
    /// The shape `-p`/`-n`/`-d` (or `infr compare`) asked for.
    Sizes,
    /// A fixed chat prompt.
    Prompt(BenchPrompt),
    /// The near-empty prompt, whose entropy never settles, so every block runs to the step cap.
    WorstCase,
}

/// One result line's measurement: a prompt, a reply limit and the seeds of its timed runs.
pub(in super::super) struct DgJob {
    line: DgLine,
    pub(super) input: DgInput,
    pub(super) n_gen: usize,
    /// Whether the reply ends at the model's end tokens.
    pub(super) stop_at_eos: bool,
    /// One timed run per seed.
    pub(in super::super) seeds: Vec<u64>,
    /// Whether a reply longer than one canvas is prepared as one: its second block warmed once,
    /// and the first block's denoise plan built again, off the clock, before each run. A run
    /// with sizes and the worst case do neither.
    pub(super) multi_block: bool,
}

impl DgJob {
    /// A run of the shape the caller names: `reps` runs of one seed, ending at end tokens
    /// unless `sampling.ignore_eos`.
    pub(super) fn sized(input: DgInput, n_gen: usize, reps: usize, cfg: &Config) -> Self {
        Self {
            line: DgLine::Sizes,
            input,
            n_gen,
            stop_at_eos: !cfg.sampling.ignore_eos,
            seeds: vec![cfg.sampling.seed.unwrap_or(DG_SEED); reps.max(1)],
            multi_block: false,
        }
    }

    /// `prompt` as a user's turn, one run per seed of the fixed list.
    fn prompt(prompt: BenchPrompt, reps: usize) -> Self {
        Self {
            line: DgLine::Prompt(prompt),
            input: DgInput::Chat(prompt.text()),
            n_gen: PROMPT_REPLY_MAX,
            // A user's reply ends where the model ends it, so these runs do not follow the
            // `sampling.ignore_eos` that `cli_flag_layer` pins for a bench: a reply forced
            // past its end would measure blocks no one asks for.
            stop_at_eos: true,
            // Seeds, because the step count depends on the draw.
            seeds: (DG_SEED..).take(reps.max(1)).collect(),
            multi_block: true,
        }
    }

    /// The same work as `-p 0 -n 128`, so its figure compares with ones measured that way.
    fn worst_case(reps: usize) -> Self {
        Self {
            line: DgLine::WorstCase,
            input: DgInput::Sentence {
                n_prompt: 0,
                depth: 0,
            },
            n_gen: WORST_CASE_GEN,
            stop_at_eos: false,
            seeds: vec![DG_SEED; reps.max(1)],
            multi_block: false,
        }
    }
}

/// What `infr bench` runs on a diffusion-gemma model.
#[derive(Debug, PartialEq, Eq)]
pub(in super::super) enum DgPlan {
    /// The `-p`/`-n`/`-d` shape, on the repeated sentence.
    Sizes {
        n_prompt: usize,
        n_gen: usize,
        depth: usize,
    },
    /// Fixed chat prompts, and the worst-case line with the whole set.
    Prompts {
        prompts: Vec<BenchPrompt>,
        worst_case: bool,
    },
}

/// The plan the flags ask for. `None` for a size is a flag not given: with none of the three,
/// the bench runs the chat prompts; any of them, at whatever value, asks for that shape.
pub(in super::super) fn dg_plan(
    n_prompt: Option<usize>,
    n_gen: Option<usize>,
    depth: Option<usize>,
    pg: bool,
    workload: Option<&WorkloadArg>,
) -> anyhow::Result<DgPlan> {
    anyhow::ensure!(
        !pg,
        "diffusion-gemma bench has no --pg equivalent (a denoise block isn't an ingest-then-reply \
         AR turn); use separate -p/-n instead — `infr bench <model> -p P -n N`"
    );
    let sized = n_prompt.is_some() || n_gen.is_some() || depth.is_some();
    match workload {
        None if sized => Ok(DgPlan::Sizes {
            n_prompt: n_prompt.unwrap_or(DEFAULT_N_PROMPT),
            n_gen: n_gen.unwrap_or(0),
            depth: depth.unwrap_or(0),
        }),
        None => Ok(DgPlan::Prompts {
            prompts: BenchPrompt::ALL_MAIN_FIRST.to_vec(),
            worst_case: true,
        }),
        Some(WorkloadArg::Prompt(prompt)) => {
            anyhow::ensure!(
                !sized,
                "`--workload prompt:{}` is a whole chat turn; it takes no -p, -n or -d",
                prompt.name()
            );
            Ok(DgPlan::Prompts {
                prompts: vec![*prompt],
                worst_case: false,
            })
        }
        Some(WorkloadArg::LlamaBench | WorkloadArg::Text { .. }) => anyhow::bail!(
            "diffusion-gemma bench needs real text for its sampler: it takes `--workload \
             prompt:NAME` (or no --workload), not `llama-bench` or `text`"
        ),
    }
}

/// The jobs of `plan`, in the order their lines print.
pub(in super::super) fn dg_jobs(plan: &DgPlan, reps: usize, cfg: &Config) -> Vec<DgJob> {
    match plan {
        &DgPlan::Sizes {
            n_prompt,
            n_gen,
            depth,
        } => vec![DgJob::sized(
            DgInput::Sentence { n_prompt, depth },
            n_gen,
            reps,
            cfg,
        )],
        DgPlan::Prompts {
            prompts,
            worst_case,
        } => prompts
            .iter()
            .map(|&p| DgJob::prompt(p, reps))
            .chain(worst_case.then(|| DgJob::worst_case(reps)))
            .collect(),
    }
}

/// The `"workload"` of a line, as its text form names it too.
fn line_workload(line: DgLine) -> String {
    match line {
        DgLine::Sizes | DgLine::WorstCase => SENTENCE_WORKLOAD.to_string(),
        DgLine::Prompt(p) => format!("prompt:{}", p.name()),
    }
}

/// The text form of one job's result.
fn dg_line_text(job: &DgJob, r: &DgBenchResult, tag: &str) -> String {
    let runs = job.seeds.len();
    let note = workload_note(&line_workload(job.line));
    let (title, steps, gen_tokens, runs) = match job.line {
        DgLine::Sizes => (
            String::new(),
            format!("{:.1} steps", r.steps),
            r.last_ng.to_string(),
            format!("{runs} reps"),
        ),
        DgLine::Prompt(p) => (
            format!(
                "{}{}: ",
                p.name(),
                if p == BenchPrompt::Coding {
                    " (main figure)"
                } else {
                    ""
                }
            ),
            format!("{:.1} steps ({}-{})", r.steps, r.steps_min, r.steps_max),
            format!("{:.0}", r.tokens),
            format!("{runs} seeds"),
        ),
        DgLine::WorstCase => (
            "worst case (near-empty prompt): ".to_string(),
            format!("{:.1} steps ({}-{})", r.steps, r.steps_min, r.steps_max),
            format!("{:.0}", r.tokens),
            format!("{runs} reps"),
        ),
    };
    if job.n_gen == 0 {
        return format!(
            "{title}pp{}: {:.1} t/s | setup {:.2}s{tag}  ({runs}){note}",
            r.last_np, r.pp_ts, r.setup_secs,
        );
    }
    format!(
        "{title}pp{}: {:.1} t/s | gen{gen_tokens}: {:.1} t/s (end-to-end) | {steps} | in-step \
         parallel {:.1} t/s | setup {:.2}s{tag}  ({runs}){note}",
        r.last_np, r.pp_ts, r.gen_ts, r.parallel_ts, r.setup_secs,
    )
}

/// The `--json` object of one job's result. Like every `infr bench` object it leads with
/// `avg_ts` (see [`super::super::report::bench_json_line`]).
fn dg_json_object(job: &DgJob, r: &DgBenchResult) -> String {
    let avg = if job.n_gen > 0 { r.gen_ts } else { r.pp_ts };
    let workload = serde_json::Value::from(line_workload(job.line));
    let line = match job.line {
        DgLine::Sizes => String::new(),
        DgLine::Prompt(p) => format!(
            ", \"prompt\": \"{}\", \"main\": {}",
            p.name(),
            p == BenchPrompt::Coding
        ),
        DgLine::WorstCase => ", \"prompt\": \"worst-case\", \"main\": false".to_string(),
    };
    // A prefill-only run (`-n 0`) denoises nothing, so it has none of these.
    let decode = if job.n_gen > 0 {
        format!(
            ", \"n_prompt\": {}, \"n_gen\": {:.1}, \"max_gen\": {}, \"pp_ts\": {:.2}, \
             \"steps\": {:.2}, \"steps_min\": {}, \"steps_max\": {}, \"parallel_ts\": {:.2}, \
             \"seeds\": {}",
            r.last_np,
            r.tokens,
            job.n_gen,
            r.pp_ts,
            r.steps,
            r.steps_min,
            r.steps_max,
            r.parallel_ts,
            serde_json::Value::from(job.seeds.clone()),
        )
    } else {
        String::new()
    };
    let device = bench_device_json(&r.device);
    format!(
        "{{\"avg_ts\": {avg:.2}, \"setup_secs\": {:.2}, \"workload\": {workload}{line}{decode}, \
         \"device\": {device}}}",
        r.setup_secs
    )
}

/// The `--json` output: one array with an object per job, in the jobs' order.
fn dg_json(jobs: &[DgJob], results: &[DgBenchResult]) -> String {
    let objects: Vec<String> = jobs
        .iter()
        .zip(results)
        .map(|(job, r)| dg_json_object(job, r))
        .collect();
    format!("[{}]", objects.join(", "))
}

/// Print one line per job, or with `--json` the array of [`dg_json`].
pub(in super::super) fn print_dg_lines(
    jobs: &[DgJob],
    results: &[DgBenchResult],
    tag: &str,
    json: bool,
) {
    if json {
        // print-ok: program OUTPUT — an `infr bench` result line (`--json` shape included).
        println!("{}", dg_json(jobs, results));
    } else {
        for (job, r) in jobs.iter().zip(results) {
            // print-ok: program OUTPUT — an `infr bench` result line.
            println!("{}", dg_line_text(job, r, tag));
        }
    }
}

#[cfg(test)]
#[path = "lines_tests.rs"]
mod tests;
