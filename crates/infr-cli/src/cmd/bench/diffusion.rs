//! The diffusion-gemma bench: its decode measurement.

use super::*;

mod lines;

pub(super) use lines::{DgInput, DgJob, DgPlan, dg_jobs, dg_plan, print_dg_lines};

/// Aggregated result of one diffusion-gemma decode measurement (`docs/models/diffusion-gemma.md`):
/// the same numbers `cmd_bench_diffusion_gemma` prints, factored out of [`dg_bench_run`] so the
/// compare arm (`ModelBench::dg_infr`) can read them directly instead of scraping this command's
/// own stdout. `pp_ts`/`gen_ts`/`parallel_ts`/`steps` are averaged over the runs;
/// `last_np`/`last_ng` are the LAST run's actual prompt/gen token counts (matches every other bench
/// arm's "label from the last rep" convention).
pub struct DgBenchResult {
    pp_ts: f64,
    /// n_gen / decode_secs — end-to-end, THIS run's own step count. NOT apples-to-apples across
    /// implementations (entropy-bound step counts are content/impl-sensitive) — see the compare
    /// arm's dg-step/dg-e2e comment for why `parallel_ts` is the metric that ratio is built on.
    pub gen_ts: f64,
    /// canvas_length * steps / decode_secs — the in-step-parallel rate: the number that reflects
    /// actual forward-pass work regardless of how many steps the entropy-bound sampler took.
    /// Directly comparable to llama.cpp's own `llama-diffusion-cli` "in-step parallel N tok/s".
    pub parallel_ts: f64,
    pub steps: f64,
    /// The fewest and the most steps of any run.
    pub(super) steps_min: usize,
    pub(super) steps_max: usize,
    /// Tokens the reply kept, averaged over the runs.
    pub(super) tokens: f64,
    /// Wall time of the one-time denoise preparation (`DiffusionGemmaSession::prepare`
    /// plus the untimed prefill that puts the session at the timed prompt length), measured before
    /// the timed runs and excluded from `pp_ts`/`gen_ts`/`parallel_ts`. Zero for `-n 0` (no
    /// denoise to prepare).
    pub setup_secs: f64,
    pub(super) last_np: usize,
    last_ng: usize,
    /// The tokens each run kept, for the tests that compare runs.
    #[cfg(test)]
    pub(super) replies: Vec<Vec<u32>>,
    pub device: infr_llama::BenchDevice,
}

/// One diffusion-gemma measurement, at the `-p`/`-n`/`-d` shape `infr compare` and an explicit
/// `infr bench` ask for; see [`dg_bench_jobs`] for the loop.
///
/// `-p P`/`-d D` behave like every other bench arm: `D` extra prompt tokens are prefilled UNTIMED
/// first, then `P` more (an exact-prefix extension of the same real-text token sequence — see
/// [`prepare_job`]) through the SAME session — its reuse forwards only the new `P` suffix, so
/// `prompt_secs` times exactly that, matching the `-d`/`-p` split every other arch's bench
/// reports. `-n N` then times the block-diffusion decode of N tokens
/// (`ceil(N / canvas_length)` whole canvas blocks — a `-n 64` request still denoises a full
/// `canvas_length`-token canvas per step, so besides the naive "committed tokens / decode secs"
/// rate this also reports the oracle's own "in-step parallel" rate (`canvas_length * steps /
/// decode_secs`, see the reference runs captured in `docs/models/diffusion-gemma.md`) — the number
/// that actually reflects how much forward-pass work ran. `-n 0` measures prefill only (pp, like
/// every other arch's `-n 0`).
///
/// `--pg` has no diffusion-shaped meaning (a denoise block isn't an ingest-then-reply AR turn) —
/// [`dg_plan`] errors clearly on it rather than silently mis-measuring. `-t`/`-u` keep their
/// generic meaning (rayon threads for the entropy-bound sampler's per-position reduction; the
/// shared prefill chunk size — DG's causal prefill rides the exact same `generate_dense_backend`
/// chunked loop as every other arch) with no DG-specific wiring needed.
#[expect(
    clippy::too_many_arguments,
    reason = "the model, shape and backend of one measurement"
)]
pub fn dg_bench_run(
    gguf: &Path,
    tok: Option<&Path>,
    n_prompt: usize,
    n_gen: usize,
    depth: usize,
    reps: usize,
    // `Some(text)`: chat-template-render + encode THIS prompt instead of the synthetic repeated
    // sentence, and ignore `n_prompt` (requires depth == 0). The compare arm passes its shared
    // natural prompt so BOTH sides' entropy-bound loops converge on the same (templated) content —
    // with the synthetic prompt infr always rode the 48-step cap while the oracle converged in ~23
    // (steps are content-sensitive, so e2e was double-penalized by prompt choice alone).
    prompt_text: Option<&str>,
    cpu: bool,
    // The Metal DG session (macOS only — see the `run_on!` dispatch in `dg_bench_jobs`). `cpu`
    // wins if both are set (matches `cmd_run`/`cmd_serve`'s precedence).
    metal: bool,
    ecfg: &Arc<Config>,
) -> anyhow::Result<DgBenchResult> {
    let input = match prompt_text {
        Some(_) if depth > 0 => {
            anyhow::bail!("dg_bench_run: prompt_text override is depth-0 only (compare's DG arm)")
        }
        Some(text) => DgInput::Chat(text.to_owned().into()),
        None => DgInput::Sentence { n_prompt, depth },
    };
    let job = DgJob::sized(input, n_gen, reps, ecfg);
    dg_bench_jobs(gguf, tok, &[job], cpu, metal, ecfg)?
        .pop()
        .context("internal: one job gives one result")
}

/// A [`DgJob`]'s prompt as token ids.
struct PreparedJob {
    /// At least `depth + p_eff` ids; a run feeds a prefix of them.
    ids: Vec<u32>,
    depth: usize,
    p_eff: usize,
}

impl PreparedJob {
    fn prefix(&self, n: usize) -> &[u32] {
        &self.ids[..n.max(1)]
    }

    /// The prompt a run's timed prefill ends at.
    fn prompt(&self) -> &[u32] {
        self.prefix(self.depth + self.p_eff)
    }
}

fn prepare_job(model: &infr_llama::SeamModel, job: &DgJob) -> anyhow::Result<PreparedJob> {
    match &job.input {
        // A chat turn is rendered through the model's chat template, as `infr run` renders it
        // and as the reference fork's own CLI does by default (`diffusion-cli.cpp`'s
        // `apply_template`). An instruction-tuned model given bare text is badly out of
        // distribution: its entropy never settles and every block runs to the step cap.
        DgInput::Chat(text) => {
            let ids = model.encode(&model.render_chat_messages(&[("user", text)])?)?;
            anyhow::ensure!(!ids.is_empty(), "the bench prompt encodes to no tokens");
            let p_eff = ids.len();
            Ok(PreparedJob {
                ids,
                depth: 0,
                p_eff,
            })
        }
        // Unlike the AR bench arms' random dummy ids (`SeamModel::bench_prompt`: an AR forward
        // does the same work whatever the logits say), DG's entropy-bound sampler converges
        // (steps run, trim point) on the ACTUAL logits — an out-of-distribution raw-id prompt
        // made the model collapse the whole canvas to one repeated token in 2 steps
        // (`trim_canvas` then cut it to 0 committed tokens), which measures a degenerate path
        // instead of the shape `-n` asks for. Encode a real repeated sentence instead (same
        // "fixed synthetic prompt" convention `bench_mtp_tg` uses) and slice it: `prefix(depth)`
        // is then an exact prefix of `prefix(depth + p_eff)` by construction, so the untimed
        // depth warm + timed suffix prefill still gets the session's prefix-diff reuse.
        &DgInput::Sentence { n_prompt, depth } => {
            // DG always needs >=1 prompt token (the canvas's causal prefix)
            let p_eff = n_prompt.max(1);
            let ids = model.encode(&MTP_SENTENCE.repeat((depth + p_eff) / 4 + 8))?;
            if ids.len() < depth + p_eff {
                anyhow::bail!(
                    "internal: synthetic bench prompt too short ({} ids for depth {depth} + p \
                     {p_eff})",
                    ids.len()
                );
            }
            Ok(PreparedJob { ids, depth, p_eff })
        }
    }
}

/// What the runs of every job share.
struct DgShape {
    canvas_len: usize,
    vocab: usize,
    eos_ids: Vec<u32>,
    eb: infr_llama::diffusion::EbConfig,
    max_ctx: usize,
}

/// Put the session at `prompt` with everything one denoise step needs built: the host
/// `token_embd` table, self-conditioning weights, denoise plans, ping pair and reducer plan. The
/// plan cache is keyed by the prompt length, so this runs at the exact length the timed run
/// prefills; `prepare` leaves the session's KV slots reset.
fn prepare_session<B: infr_core::backend::Backend>(
    sess: &mut infr_llama::seam::model::DiffusionGemmaSession<B>,
    model: &infr_llama::SeamModel,
    job: &PreparedJob,
    canvas_len: usize,
) -> anyhow::Result<()> {
    sess.reset();
    if job.depth > 0 {
        sess.prefill(model, job.prefix(job.depth))?;
    }
    sess.prefill(model, job.prompt())?;
    sess.prepare(model, &vec![0u32; canvas_len])
}

/// Run once, off the clock, what only the second block of a reply runs: the prefill of one
/// committed canvas behind the prompt, and a denoise at that longer length. Their pipelines are
/// built on first use, which would otherwise fall inside the first timed run's decode.
fn warm_second_block<B: infr_core::backend::Backend>(
    sess: &mut infr_llama::seam::model::DiffusionGemmaSession<B>,
    model: &infr_llama::SeamModel,
    job: &PreparedJob,
    canvas_len: usize,
) -> anyhow::Result<()> {
    let prompt = job.prompt();
    // The committed tokens' values change no shape, so the prompt's own stand in for them.
    let committed: Vec<u32> = prompt
        .iter()
        .copied()
        .cycle()
        .take(prompt.len() + canvas_len)
        .collect();
    sess.reset();
    sess.prefill(model, prompt)?;
    sess.prefill(model, &committed)?;
    sess.prepare(model, &vec![0u32; canvas_len])
}

/// The timed runs of one job, one per seed, on a session the other jobs share.
fn run_dg_job<B: infr_core::backend::Backend>(
    sess: &mut infr_llama::seam::model::DiffusionGemmaSession<B>,
    model: &infr_llama::SeamModel,
    job: &DgJob,
    prompt: &PreparedJob,
    shape: &DgShape,
    device: &infr_llama::BenchDevice,
) -> anyhow::Result<DgBenchResult> {
    use infr_llama::diffusion::diffusion_generate;
    let PreparedJob { depth, p_eff, .. } = *prompt;
    let mut pps = Vec::with_capacity(job.seeds.len());
    let mut gens = Vec::with_capacity(job.seeds.len());
    let mut steps_v = Vec::with_capacity(job.seeds.len());
    let mut parallel_v = Vec::with_capacity(job.seeds.len());
    let mut tokens_v = Vec::with_capacity(job.seeds.len());
    let (mut last_np, mut last_ng) = (0usize, 0usize);
    #[cfg(test)]
    let mut replies = Vec::with_capacity(job.seeds.len());
    let multi_block = job.multi_block && job.n_gen > shape.canvas_len;
    let mut setup_secs = 0.0f64;
    // One-time denoise state, built BEFORE the timed runs and reported separately, so the decode
    // numbers exclude it. `-n 0` never denoises, so it builds none of it and reports zero setup.
    if job.n_gen > 0 {
        let t_setup = std::time::Instant::now();
        prepare_session(sess, model, prompt, shape.canvas_len)?;
        setup_secs = t_setup.elapsed().as_secs_f64();
    }
    if multi_block {
        warm_second_block(sess, model, prompt, shape.canvas_len)?;
    }
    let eos_ids: &[u32] = if job.stop_at_eos { &shape.eos_ids } else { &[] };
    for &seed in &job.seeds {
        // A reply of several blocks, like the warm-up of one, leaves the plan cache at a later
        // block's prompt length, so build the first block's again off the clock: every run then
        // starts the same way.
        if multi_block {
            prepare_session(sess, model, prompt, shape.canvas_len)?;
        }
        // Reset KV positions and `sc_ping_valid` between runs while keeping weights,
        // buffers, and the 1.48 GB `sc_embt` soft-embedding weight resident across runs.
        sess.reset();
        if depth > 0 {
            sess.prefill(model, prompt.prefix(depth))?; // untimed depth warm
        }
        if job.n_gen == 0 {
            // pp-only: no canvas denoise, just the timed prefill (matches every other
            // arch's `-n 0` meaning).
            let t0 = std::time::Instant::now();
            sess.prefill(model, prompt.prompt())?;
            let secs = t0.elapsed().as_secs_f64();
            // A stopped run's rate is over work it cut, so none is reported.
            infr_core::shutdown::ensure_not_requested()?;
            pps.push(p_eff as f64 / secs.max(1e-9));
            last_np = p_eff;
        } else {
            let result = diffusion_generate(
                sess,
                model,
                prompt.prompt(),
                shape.canvas_len,
                shape.vocab,
                eos_ids,
                &shape.eb,
                job.n_gen,
                seed,
                shape.max_ctx,
                None,
                None,
                None, // benchmark: no request to abort
            )?;
            infr_core::shutdown::ensure_not_requested()?;
            let secs = result.stats.decode_secs.max(1e-9);
            pps.push(p_eff as f64 / result.stats.prompt_secs.max(1e-9));
            gens.push(result.stats.n_gen as f64 / secs);
            parallel_v.push((shape.canvas_len * result.steps) as f64 / secs);
            steps_v.push(result.steps);
            tokens_v.push(result.stats.n_gen as f64);
            last_np = p_eff;
            last_ng = result.stats.n_gen;
            #[cfg(test)]
            replies.push(result.tokens);
        }
    }
    let avg = |v: &[f64]| v.iter().sum::<f64>() / v.len().max(1) as f64;
    Ok(DgBenchResult {
        pp_ts: avg(&pps),
        gen_ts: avg(&gens),
        parallel_ts: avg(&parallel_v),
        steps: steps_v.iter().sum::<usize>() as f64 / steps_v.len().max(1) as f64,
        steps_min: steps_v.iter().copied().min().unwrap_or(0),
        steps_max: steps_v.iter().copied().max().unwrap_or(0),
        tokens: avg(&tokens_v),
        setup_secs,
        last_np,
        last_ng,
        #[cfg(test)]
        replies,
        device: device.clone(),
    })
}

/// Core diffusion-gemma decode loop (`docs/models/diffusion-gemma.md`): loads the model once and
/// drives `crate::diffusion::diffusion_generate` directly over one persistent
/// `DiffusionGemmaSession` for every job — the SAME primitive `DiffusionGemmaChat::generate`
/// (run/serve) uses — rather than going through the generic `ChatModel::generate`, because bench
/// needs the step counts `GenStats` alone doesn't carry. Returns one result per job, in order.
pub(super) fn dg_bench_jobs(
    gguf: &Path,
    tok: Option<&Path>,
    jobs: &[DgJob],
    cpu: bool,
    metal: bool,
    ecfg: &Arc<Config>,
) -> anyhow::Result<Vec<DgBenchResult>> {
    use infr_llama::diffusion::EbConfig;
    let model = infr_llama::SeamModel::load_with(gguf, tok, ecfg.clone())?;
    // Stamped from the loaded model's own descriptors and checked before any figure is returned,
    // so every caller reports only what was measured against an unchanged file.
    let watch = model.weight_watch()?;
    let cfg = model.config();
    let canvas_len = cfg.canvas_length.max(1);
    // Every prompt is encoded before any run, and one context fits the longest.
    let prompts = jobs
        .iter()
        .map(|job| prepare_job(&model, job))
        .collect::<anyhow::Result<Vec<_>>>()?;
    let max_ctx = jobs
        .iter()
        .zip(&prompts)
        .map(|(job, prompt)| {
            let blocks = job.n_gen.div_ceil(canvas_len).max(1);
            prompt.depth + prompt.p_eff + blocks * canvas_len + 64
        })
        .max()
        .context("internal: no job to bench")?;
    // Padded on Vulkan only: see `SeamModel::bench_ctx`.
    let max_ctx = if cpu || metal {
        max_ctx
    } else {
        model.bench_ctx(max_ctx)
    };
    let shape = DgShape {
        canvas_len,
        vocab: cfg.vocab,
        eos_ids: cfg.eos_ids.clone(),
        eb: EbConfig::from_config(cfg),
        max_ctx,
    };
    // Untimed pipeline-warmup tokens: NOT a prefix of a timed sequence (reversed), so the
    // warmup only pre-compiles the lazily-built prefill pipelines before the runs reset
    // the session, matching the AR bench arms' untimed warmup (a cold DG prefill measured
    // 26 t/s vs 1424 t/s warm — all one-time compile).
    let first = &prompts[0].ids;
    let warm_ids: Vec<u32> = first[..8.min(first.len())].iter().rev().copied().collect();

    macro_rules! run_on {
        ($sess:expr) => {{
            let mut sess = $sess;
            let device = sess.bench_device();
            // Warm up prefill pipelines once on this session.
            sess.prefill(&model, &warm_ids)?;
            jobs.iter()
                .zip(&prompts)
                .map(|(job, prompt)| run_dg_job(&mut sess, &model, job, prompt, &shape, &device))
                .collect::<anyhow::Result<Vec<_>>>()?
        }};
    }

    let results = if cpu {
        run_on!(model.diffusion_gemma_cpu_session(max_ctx))
    } else if metal {
        // Metal DG session, macOS only — the non-macOS build still compiles this
        // arm (errors clearly at runtime instead), matching every other INFR_METAL arm.
        #[cfg(metal_backend)]
        {
            run_on!(model.diffusion_gemma_metal_session(max_ctx)?)
        }
        #[cfg(not(metal_backend))]
        {
            return Err(metal_unavailable());
        }
    } else {
        #[cfg(vulkan_backend)]
        {
            run_on!(model.diffusion_gemma_vulkan_session(max_ctx)?)
        }
        #[cfg(not(vulkan_backend))]
        {
            return Err(vulkan_unavailable());
        }
    };

    watch.check()?;
    Ok(results)
}

/// diffusion-gemma bench (`docs/models/diffusion-gemma.md`): llama-bench has no diffusion mode
/// (no llama.cpp comparison possible via `llama-bench` — this is infr-only reporting; `infr
/// compare`'s DG arm instead shells `llama-diffusion-cli` from the fork directly, see
/// `ModelBench::llama_diffusion`), so this runs the jobs `plan` asks for and prints a line each.
#[expect(
    clippy::too_many_arguments,
    reason = "the shape of one bench and how to report it"
)]
pub(super) fn cmd_bench_diffusion_gemma(
    gguf: &Path,
    tok: Option<&Path>,
    plan: &DgPlan,
    reps: usize,
    cpu: bool,
    metal: bool,
    json: bool,
    cfg: &Arc<Config>,
) -> anyhow::Result<()> {
    let jobs = dg_jobs(plan, reps, cfg);
    let results = dg_bench_jobs(gguf, tok, &jobs, cpu, metal, cfg)?;
    let tag = if cpu {
        " [cpu]"
    } else if metal {
        " [metal]"
    } else {
        ""
    };
    print_dg_lines(&jobs, &results, tag, json);
    Ok(())
}
