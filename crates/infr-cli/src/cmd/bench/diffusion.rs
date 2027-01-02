//! The diffusion-gemma bench: its decode measurement and its result line.

use super::report::{bench_device_json, workload_note};
use super::*;

/// Aggregated result of one diffusion-gemma decode measurement (`docs/models/diffusion-gemma.md`):
/// the same numbers `cmd_bench_diffusion_gemma` prints, factored out of [`dg_bench_run`] so the
/// compare arm (`ModelBench::dg_infr`) can read them directly instead of scraping this command's
/// own stdout. `pp_ts`/`gen_ts`/`parallel_ts`/`steps` are already averaged over `reps`;
/// `last_np`/`last_ng` are the LAST rep's actual prompt/gen token counts (matches every other bench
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
    /// Wall time of the one-time per-session denoise preparation (`DiffusionGemmaSession::prepare`
    /// plus the untimed prefill that puts the session at the timed prompt length), measured before
    /// the timed reps and excluded from `pp_ts`/`gen_ts`/`parallel_ts`. Zero for `-n 0` (no denoise
    /// to prepare).
    pub setup_secs: f64,
    last_np: usize,
    last_ng: usize,
    pub device: infr_llama::BenchDevice,
}

/// Core diffusion-gemma decode loop (`docs/models/diffusion-gemma.md`): drives
/// `crate::diffusion::diffusion_generate` directly over a persistent `DiffusionGemmaSession` — the
/// SAME primitive `DiffusionGemmaChat::generate` (run/serve) uses — rather than going through the
/// generic `ChatModel::generate`, because bench needs the step/block counts `GenStats` alone
/// doesn't carry. Used by BOTH `cmd_bench_diffusion_gemma` (prints the result) and
/// `ModelBench::dg_infr` (the `compare`/`compare --sweep` DG arm — reads the result directly
/// instead of shelling out to `infr bench` and parsing its printed text, which is what every OTHER
/// arch's compare arm does via `infr bench --json`; DG's bench has no `--json` support for the
/// per-step fields).
///
/// `-p P`/`-d D` behave like every other bench arm: `D` extra prompt tokens are prefilled UNTIMED
/// first, then `P` more (an exact-prefix extension of the same real-text token sequence — see the
/// in-body comment on why NOT the AR arms' random dummy ids) through the SAME session — its reuse
/// forwards only the new `P` suffix, so `prompt_secs` times exactly that, matching the `-d`/`-p`
/// split every other arch's bench reports. `-n N` then times the block-diffusion decode of N tokens
/// (`ceil(N / canvas_length)` whole canvas blocks — a `-n 64` request still denoises a full
/// `canvas_length`-token canvas per step, so besides the naive "committed tokens / decode secs"
/// rate this also reports the oracle's own "in-step parallel" rate (`canvas_length * steps /
/// decode_secs`, see the reference runs captured in `docs/models/diffusion-gemma.md`) — the number
/// that actually reflects how much forward-pass work ran. `-n 0` measures prefill only (pp, like
/// every other arch's `-n 0`).
///
/// `--pg` has no diffusion-shaped meaning (a denoise block isn't an ingest-then-reply AR turn) —
/// `cmd_bench_diffusion_gemma` errors clearly on it rather than silently mis-measuring; this
/// function itself has no `pg` parameter at all. `-t`/`-u` keep their generic meaning (rayon
/// threads for the entropy-bound sampler's per-position reduction; the shared prefill chunk size —
/// DG's causal prefill rides the exact same `generate_dense_backend` chunked loop as every other
/// arch) with no DG-specific wiring needed.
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
    // (steps are content-sensitive, so e2e was double-penalized by prompt choice alone). See the
    // `prompt_ids` binding below for why this is templated, not raw-encoded.
    prompt_text: Option<&str>,
    cpu: bool,
    // The Metal DG session (macOS only — see the `one_rep!` dispatch below). `cpu` wins
    // if both are set (matches `cmd_run`/`cmd_serve`'s precedence).
    metal: bool,
    ecfg: &Arc<Config>,
) -> anyhow::Result<DgBenchResult> {
    use infr_llama::diffusion::{EbConfig, diffusion_generate};
    let model = infr_llama::SeamModel::load_with(gguf, tok, ecfg.clone())?;
    // Stamped from the loaded model's own descriptors and checked before any figure is returned,
    // so both callers report only what was measured against an unchanged file.
    let watch = model.weight_watch()?;
    let cfg = model.config();
    let canvas_len = cfg.canvas_length.max(1);
    let vocab = cfg.vocab;
    let eb = EbConfig::from_config(cfg);
    // `sampling.ignore_eos` (INFR_IGNORE_EOS — `cmd_bench` always pins it through the CLI flag
    // layer, see `cli_flag_layer`): a fixed generation budget should never early-stop on an EOS
    // id, matching every AR bench arm's semantics for the same knob.
    let eos_ids: Vec<u32> = if ecfg.sampling.ignore_eos {
        Vec::new()
    } else {
        cfg.eos_ids.clone()
    };
    // `sampling.seed`; `42` is THIS path's fallback (the knob has two defaults in the tree and
    // both stay at their sites).
    let seed: u64 = ecfg.sampling.seed.unwrap_or(42);

    if prompt_text.is_some() && depth > 0 {
        anyhow::bail!("dg_bench_run: prompt_text override is depth-0 only (compare's DG arm)");
    }
    // Real-prompt mode (compare's DG arm): the reference fork's OWN CLI applies the model's chat
    // template by default before it ever decodes `-p`'s text (`common_params::enable_chat_template`
    // defaults `true`; `diffusion-cli.cpp`'s `apply_template`/`common_chat_templates_apply`, called
    // unless `--no-chat-template` is passed — which the compare arm's `llama_diffusion` invocation
    // does NOT pass). So the oracle's ~23-step convergence is measured on a rendered
    // `<start_of_turn>user ... <start_of_turn>model` turn, never on the bare sentence. Encoding the
    // bare sentence here (as this used to) fed our side a badly out-of-distribution prompt for an
    // instruction-tuned model: entropy never settled — `INFR_PROF_DIFFUSION_TRACE=1` showed it
    // oscillating (not monotonically falling) with acceptance stuck near 1/256 for dozens of steps
    // — so infr rode the full step cap on EVERY block while the fork, decoding the SAME text but
    // templated, converged normally. Render the identical single-user-turn template `cmd_run`/
    // `DiffusionGemmaChat` already use for a real chat reply, so both tools decode the model's
    // actual instruction-tuned input shape instead of two different prompts that merely share text.
    let prompt_ids = prompt_text
        .map(|text| model.encode(&model.render_chat_messages(&[("user", text)])?))
        .transpose()?;
    let p_eff = match &prompt_ids {
        Some(ids) => ids.len().max(1),
        None => n_prompt.max(1), // DG always needs >=1 prompt token (the canvas's causal prefix)
    };
    let blocks_wanted = if n_gen > 0 {
        n_gen.div_ceil(canvas_len).max(1)
    } else {
        1
    };
    let max_ctx = depth + p_eff + blocks_wanted * canvas_len + 64;
    // Padded on Vulkan only: see `SeamModel::bench_ctx`.
    let max_ctx = if cpu || metal {
        max_ctx
    } else {
        model.bench_ctx(max_ctx)
    };

    // Unlike the AR bench arms' random dummy ids (`SeamModel::bench_prompt`: an AR forward does
    // the same work whatever the logits say), DG's entropy-bound sampler converges (steps run,
    // trim point) on the ACTUAL logits — an out-of-distribution raw-id prompt made the model
    // collapse the whole canvas to one repeated token in 2 steps (`trim_canvas` then cut it to 0
    // committed tokens), which measures a degenerate path instead of the shape `-n` asks for.
    // Encode a real repeated sentence instead (same "fixed synthetic prompt" convention
    // `bench_mtp_tg` uses) and slice it: `dummy(depth)` is then an exact prefix of
    // `dummy(depth + p_eff)` by construction, so the untimed depth warm + timed suffix prefill
    // still gets the session's prefix-diff reuse.
    let full_ids = match prompt_ids {
        Some(ids) => ids,
        None => {
            let long_text = MTP_SENTENCE.repeat((depth + p_eff) / 4 + 8);
            model.encode(&long_text)?
        }
    };
    if full_ids.len() < depth + p_eff {
        anyhow::bail!(
            "internal: synthetic bench prompt too short ({} ids for depth {depth} + p {p_eff})",
            full_ids.len()
        );
    }
    let dummy = |n: usize| -> Vec<u32> { full_ids[..n.max(1)].to_vec() };

    let mut pps = Vec::with_capacity(reps.max(1));
    let mut gens = Vec::with_capacity(reps.max(1));
    let mut steps_v = Vec::with_capacity(reps.max(1));
    let mut parallel_v = Vec::with_capacity(reps.max(1));
    let (mut last_np, mut last_ng) = (0usize, 0usize);
    let mut setup_secs = 0.0f64;
    // Untimed pipeline-warmup tokens: NOT a prefix of the timed sequence (reversed), so the
    // warmup only pre-compiles the lazily-built prefill pipelines before the rep loop resets
    // the session, matching the AR bench arms' untimed warmup (a cold DG prefill measured
    // 26 t/s vs 1424 t/s warm — all one-time compile).
    let warm_ids: Vec<u32> = full_ids[..8.min(full_ids.len())]
        .iter()
        .rev()
        .copied()
        .collect();

    #[expect(
        clippy::too_many_arguments,
        reason = "the shared rep loop over one persistent DiffusionGemmaSession"
    )]
    fn run_dg_reps<B: infr_core::backend::Backend>(
        sess: &mut infr_llama::seam::model::DiffusionGemmaSession<B>,
        model: &infr_llama::SeamModel,
        warm_ids: &[u32],
        dummy: &dyn Fn(usize) -> Vec<u32>,
        depth: usize,
        p_eff: usize,
        n_gen: usize,
        canvas_len: usize,
        vocab: usize,
        eos_ids: &[u32],
        eb: &EbConfig,
        seed: u64,
        max_ctx: usize,
        reps: usize,
        pps: &mut Vec<f64>,
        gens: &mut Vec<f64>,
        parallel_v: &mut Vec<f64>,
        steps_v: &mut Vec<f64>,
        setup_secs: &mut f64,
        last_np: &mut usize,
        last_ng: &mut usize,
    ) -> anyhow::Result<()> {
        // Warm up prefill pipelines once on this session before resetting for the timed reps.
        sess.prefill(model, warm_ids)?;
        // One-time per-session denoise state (host `token_embd` table, self-conditioning
        // weights, denoise plans, ping pair, reducer plan) built BEFORE the timed reps and
        // reported separately, so the decode numbers exclude it. The plan cache is keyed by the
        // prompt length, so warm at the exact prompt length the timed reps run at; `prepare`
        // leaves the session's KV slots reset. `-n 0` never denoises, so it builds none of it
        // and reports zero setup.
        if n_gen > 0 {
            let t_setup = std::time::Instant::now();
            if depth > 0 {
                sess.prefill(model, &dummy(depth))?;
            }
            sess.prefill(model, &dummy(depth + p_eff))?;
            let canvas_tokens = vec![0u32; canvas_len];
            sess.prepare(model, &canvas_tokens)?;
            *setup_secs = t_setup.elapsed().as_secs_f64();
        }
        for _ in 0..reps.max(1) {
            // Reset KV positions and `sc_ping_valid` between reps while keeping weights,
            // buffers, and the 1.48 GB `sc_embt` soft-embedding weight resident across reps.
            sess.reset();
            if depth > 0 {
                sess.prefill(model, &dummy(depth))?; // untimed depth warm
            }
            if n_gen == 0 {
                // pp-only: no canvas denoise, just the timed prefill (matches every other
                // arch's `-n 0` meaning).
                let t0 = std::time::Instant::now();
                sess.prefill(model, &dummy(depth + p_eff))?;
                let secs = t0.elapsed().as_secs_f64();
                // A stopped run's rate is over work it cut, so none is reported.
                infr_core::shutdown::ensure_not_requested()?;
                pps.push(p_eff as f64 / secs.max(1e-9));
                *last_np = p_eff;
            } else {
                let result = diffusion_generate(
                    sess,
                    model,
                    &dummy(depth + p_eff),
                    canvas_len,
                    vocab,
                    eos_ids,
                    eb,
                    n_gen,
                    seed,
                    max_ctx,
                    None,
                    None,
                    None, // benchmark: no request to abort
                )?;
                infr_core::shutdown::ensure_not_requested()?;
                pps.push(p_eff as f64 / result.stats.prompt_secs.max(1e-9));
                gens.push(result.stats.n_gen as f64 / result.stats.decode_secs.max(1e-9));
                parallel_v
                    .push((canvas_len * result.steps) as f64 / result.stats.decode_secs.max(1e-9));
                steps_v.push(result.steps as f64);
                *last_np = p_eff;
                *last_ng = result.stats.n_gen;
            }
        }
        Ok(())
    }

    macro_rules! run_on {
        ($sess:expr) => {{
            let mut sess = $sess;
            let dev = sess.bench_device();
            run_dg_reps(
                &mut sess,
                &model,
                &warm_ids,
                &dummy,
                depth,
                p_eff,
                n_gen,
                canvas_len,
                vocab,
                &eos_ids,
                &eb,
                seed,
                max_ctx,
                reps,
                &mut pps,
                &mut gens,
                &mut parallel_v,
                &mut steps_v,
                &mut setup_secs,
                &mut last_np,
                &mut last_ng,
            )?;
            dev
        }};
    }

    let device = if cpu {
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
    let avg = |v: &[f64]| v.iter().sum::<f64>() / v.len().max(1) as f64;
    Ok(DgBenchResult {
        pp_ts: avg(&pps),
        gen_ts: avg(&gens),
        parallel_ts: avg(&parallel_v),
        steps: avg(&steps_v),
        setup_secs,
        last_np,
        last_ng,
        device,
    })
}

/// diffusion-gemma bench (`docs/models/diffusion-gemma.md`): llama-bench has no diffusion mode
/// (no llama.cpp comparison possible via `llama-bench` — this is infr-only reporting; `infr
/// compare`'s DG arm instead shells `llama-diffusion-cli` from the fork directly, see
/// `ModelBench::llama_diffusion`), so this drives [`dg_bench_run`] and formats its result. See
/// `dg_bench_run`'s doc comment for the -p/-n/-d semantics.
#[expect(
    clippy::too_many_arguments,
    reason = "the shape of one bench and how to report it"
)]
pub(super) fn cmd_bench_diffusion_gemma(
    gguf: &Path,
    tok: Option<&Path>,
    n_prompt: usize,
    n_gen: usize,
    depth: usize,
    pg: Option<(usize, usize)>,
    reps: usize,
    cpu: bool,
    metal: bool,
    json: bool,
    cfg: &Arc<Config>,
) -> anyhow::Result<()> {
    if pg.is_some() {
        anyhow::bail!(
            "diffusion-gemma bench has no --pg equivalent (a denoise block isn't an ingest-then-reply \
             AR turn); use separate -p/-n instead — `infr bench <model> -p P -n N`"
        );
    }
    let r = dg_bench_run(
        gguf, tok, n_prompt, n_gen, depth, reps, None, cpu, metal, cfg,
    )?;
    let tag = if cpu {
        " [cpu]"
    } else if metal {
        " [metal]"
    } else {
        ""
    };
    if json {
        let a = if n_gen > 0 { r.gen_ts } else { r.pp_ts };
        let device = bench_device_json(&r.device);
        // print-ok: program OUTPUT — an `infr bench` result line (`--json` shape included).
        println!(
            "[{{\"avg_ts\": {a:.2}, \"setup_secs\": {:.2}, \"workload\": \"{SENTENCE_WORKLOAD}\", \"device\": {device}}}]",
            r.setup_secs
        );
    } else if n_gen > 0 {
        // print-ok: program OUTPUT — an `infr bench` result line (`--json` shape included).
        println!(
            "pp{}: {:.1} t/s | gen{}: {:.1} t/s (end-to-end) | {:.1} steps | in-step parallel {:.1} t/s | setup {:.2}s{tag}  ({reps} reps){}",
            r.last_np,
            r.pp_ts,
            r.last_ng,
            r.gen_ts,
            r.steps,
            r.parallel_ts,
            r.setup_secs,
            workload_note(SENTENCE_WORKLOAD),
        );
    } else {
        // print-ok: program OUTPUT — an `infr bench` result line (`--json` shape included).
        println!(
            "pp{}: {:.1} t/s | setup {:.2}s{tag}  ({reps} reps){}",
            r.last_np,
            r.pp_ts,
            r.setup_secs,
            workload_note(SENTENCE_WORKLOAD),
        );
    }
    Ok(())
}
