//! `infr bench`.

use crate::*;

mod diffusion;
mod embedding;
mod report;

pub use diffusion::{DgBenchResult, dg_bench_run};
use diffusion::{cmd_bench_diffusion_gemma, dg_plan};
use embedding::{embedding_bench, embedding_line};
use report::print_bench_avg;
#[cfg(any(vulkan_backend, metal_backend))]
use report::print_bench_avg_mtp;

/// The most tokens `infr bench`'s sizes may add up to: far past any context, and small enough that
/// the sums its arms make of them cannot overflow.
const MAX_BENCH_TOKENS: usize = u32::MAX as usize;

/// Refuse sizes (`-p`, `-n`, `-d`, `--pg`) that add up past [`MAX_BENCH_TOKENS`].
fn check_bench_sizes(
    n_prompt: usize,
    n_gen: usize,
    depth: usize,
    pg: Option<(usize, usize)>,
) -> anyhow::Result<()> {
    let (p, g) = pg.unwrap_or_default();
    [n_prompt, n_gen, depth, p, g]
        .into_iter()
        .try_fold(0usize, usize::checked_add)
        .filter(|&tokens| tokens <= MAX_BENCH_TOKENS)
        .map(drop)
        .context("`-p`, `-n`, `-d` and `--pg` ask for more tokens than any context holds")
}

/// `-p` where it is not given.
const DEFAULT_N_PROMPT: usize = 512;

/// `--rep-pause-ms` as the time each rep waits.
fn rep_pause_from_ms(ms: f64) -> anyhow::Result<std::time::Duration> {
    std::time::Duration::try_from_secs_f64(ms / 1e3)
        .context("`--rep-pause-ms` takes a time of zero or more milliseconds")
}

/// Benchmark prefill (pp) or decode (tg) tok/s with the same -p/-n/-d/-r interface as
/// `llama-bench`, so `infr bench` and `llama-bench` are directly comparable: by default it feeds
/// `llama-bench`'s workload (random ids everywhere, the decode included), which matters on a
/// routed-expert model, where the ids choose the experts (`infr_llama::BenchWorkload`).
/// `prefill_chunk` policy for the prefill batching (the engine's real path).
#[expect(
    clippy::too_many_arguments,
    reason = "one parameter per `infr bench` flag"
)]
pub fn cmd_bench(
    model: &str,
    // The sizes as given: `None` is a flag left out, which a diffusion-gemma bench tells from a
    // given value.
    given_prompt: Option<usize>,
    given_gen: Option<usize>,
    given_depth: Option<usize>,
    pg: Option<String>,
    reps: usize,
    ngl: usize,
    json: bool,
    workload: Option<String>,
    rep_pause_ms: f64,
    mtp: bool,
    cfg: &Arc<Config>,
) -> anyhow::Result<()> {
    let rep_pause = rep_pause_from_ms(rep_pause_ms)?;
    let n_prompt = given_prompt.unwrap_or(DEFAULT_N_PROMPT);
    let n_gen = given_gen.unwrap_or(0);
    let depth = given_depth.unwrap_or(0);
    // `--dev`/`-u`/`-t` reached the engine before the model loads: `--dev` and `-u` through this
    // `cfg` (which `VulkanBackend::new_with` reads its device pick off), `-t` through rayon's
    // global thread pool. So `--dev metal`/`--dev cpu` route here exactly like a raw
    // `INFR_DEV=metal`/`INFR_DEV=cpu` invocation.
    // Bench also pins `sampling.ignore_eos` (see `cli_flag_layer`): benchmarks decode a FIXED token
    // count (llama-bench semantics) and never stop at EOS — a model that emits EOS instantly on the
    // dummy context would otherwise report fictional tok/s.
    // -pg "P,G": a coding-agent turn (ingest P then generate G); throughput = (P+G)/time.
    let pg = pg
        .map(|s| -> anyhow::Result<(usize, usize)> {
            let (p, g) = s.split_once(',').context("--pg expects `P,G`")?;
            Ok((p.trim().parse()?, g.trim().parse()?))
        })
        .transpose()?;
    check_bench_sizes(n_prompt, n_gen, depth, pg)?;
    // `--mtp` asks for the MTP self-speculative decode arm alongside the baseline. Its
    // preconditions that need no model are refused by name HERE, before any file is looked for;
    // the `-n 0` and `--pg` ones first, then the device ones once the backend and `[multi]` are
    // resolved, and the head one once the GGUF is. Without `--mtp` no path below loads an MTP
    // head, so a plain `infr bench` matches `llama-bench` (which has no MTP arm at all).
    if mtp {
        anyhow::ensure!(
            pg.is_none(),
            "`--mtp` measures the MTP decode arm, which has no `--pg` turn equivalent"
        );
        anyhow::ensure!(
            n_gen > 0,
            "`--mtp` measures the MTP decode arm, which needs a decode: pass `-n > 0`"
        );
    }
    let workload_arg = workload
        .as_deref()
        .map(WorkloadArg::parse)
        .transpose()?
        .unwrap_or(WorkloadArg::LlamaBench);
    // ONE backend reader shared with `cmd_run`/`cmd_serve` ([`selected_backend`], METAL > CPU >
    // Vulkan) — bench used to read CPU before METAL, disagreeing with run/serve. `-ngl 0` is
    // bench's own extra "force the CPU reference backend" gate (llama-bench semantics), so it wins
    // first.
    let backend = if ngl == 0 {
        Backend::Cpu
    } else {
        selected_backend(cfg)?
    };
    // Refused as soon as the device is chosen, before any model file is looked for.
    let multi = infr_llama::BenchMulti::resolve(cfg)?;
    if let Some(m) = &multi {
        if cfg!(not(vulkan_backend)) {
            return Err(vulkan_unavailable());
        }
        if !matches!(backend, Backend::Vulkan(_)) {
            anyhow::bail!(
                "{} is a Vulkan {} path — not compatible with INFR_DEV=cpu / -ngl 0 / INFR_DEV=metal / diffusion",
                m.mode.env_var(),
                m.mode.model_kind(),
            );
        }
    }
    if cfg!(not(metal_backend)) && matches!(backend, Backend::Metal) {
        return Err(metal_unavailable());
    }
    if cfg!(not(vulkan_backend)) && matches!(backend, Backend::Vulkan(_)) {
        return Err(vulkan_unavailable());
    }
    if mtp {
        anyhow::ensure!(
            multi.is_none(),
            "`--mtp` runs the MTP driver on one device — not compatible with a [multi] split"
        );
        anyhow::ensure!(
            !matches!(backend, Backend::Cpu),
            "`--mtp` runs on a Vulkan or Metal device, not the CPU reference backend (`-ngl 0` / \
             `--dev cpu`)"
        );
    }
    anyhow::ensure!(
        rep_pause.is_zero() || matches!(backend, Backend::Vulkan(_)),
        "`--rep-pause-ms` is for the Vulkan backend"
    );
    cfg.rope.yarn_opt_in().map_err(anyhow::Error::msg)?;
    let (gguf, tok) = resolve(model, cfg)?;
    // diffusion-gemma (docs/models/diffusion-gemma.md): llama-bench has no diffusion mode, so
    // `infr bench` measures infr's OWN decode shape (block prefill + canvas denoise, see
    // `cmd_bench_diffusion_gemma`'s doc) instead of routing through the AR pp/tg arms below.
    let is_dg = infr_llama::diffusion::is_diffusion_gemma(&gguf)?;
    if let Some(m) = &multi
        && (is_dg || infr_llama::diffusion::is_text_diffusion(&gguf)?)
    {
        anyhow::bail!(
            "{} is a Vulkan {} path — not compatible with INFR_DEV=cpu / -ngl 0 / INFR_DEV=metal / diffusion",
            m.mode.env_var(),
            m.mode.model_kind(),
        );
    }
    if is_dg {
        anyhow::ensure!(!mtp, "`--mtp` does not apply to diffusion-gemma");
        anyhow::ensure!(
            rep_pause.is_zero(),
            "`--rep-pause-ms` does not apply to diffusion-gemma"
        );
        let plan = dg_plan(
            given_prompt,
            given_gen,
            given_depth,
            pg.is_some(),
            workload.is_some().then_some(&workload_arg),
        )?;
        let metal = matches!(backend, Backend::Metal);
        let cpu = matches!(backend, Backend::Cpu);
        return cmd_bench_diffusion_gemma(
            &gguf,
            tok.as_deref(),
            &plan,
            reps,
            cpu,
            metal,
            json,
            cfg,
        );
    }
    if let WorkloadArg::Prompt(p) = &workload_arg {
        anyhow::bail!(
            "`--workload prompt:{}` is a chat prompt of the diffusion-gemma bench; this model \
             takes `llama-bench`, `text` or `text:FILE`",
            p.name()
        );
    }
    if infr_llama::arch::is_embedding_only(&gguf)? {
        anyhow::ensure!(
            n_gen == 0 && pg.is_none(),
            "`{model}` is an embedding model and generates nothing: it takes `-p` alone, not \
             `-n` or `--pg`"
        );
        anyhow::ensure!(
            depth == 0,
            "`{model}` is an embedding model and has no depth: it takes `-p` alone, not `-d`"
        );
        anyhow::ensure!(
            !mtp && multi.is_none() && rep_pause.is_zero(),
            "`--mtp`, `--rep-pause-ms` and a [multi] split do not apply to an embedding model"
        );
        anyhow::ensure!(
            matches!(workload_arg, WorkloadArg::LlamaBench),
            "an embedding model is timed on the `llama-bench` workload alone"
        );
        let cpu = matches!(backend, Backend::Cpu);
        let bench = embedding_bench(&gguf, tok.as_deref(), n_prompt, reps, cpu, cfg)?;
        // print-ok: program OUTPUT — an `infr bench` result line (`--json` shape included).
        println!("{}", embedding_line(&bench, json));
        return Ok(());
    }
    if mtp {
        // Cheap header check first, for the message; `load_mtp_head` itself then validates the
        // rest of its gates (dense qwen35, `nextn == 1`, not MoE/`prism.hadamard`/`hy_v4_flash`,
        // every head tensor present and shaped) right after the model loads, before any rep is
        // timed.
        anyhow::ensure!(
            infr_llama::mtp::has_mtp_head(&gguf)?,
            "`--mtp` needs a model that ships an MTP head infr can load, and `{model}`'s GGUF has \
             none (`nextn_predict_layers` is absent, 0, or the GGUF is unreadable)"
        );
    }
    // qwen35 (Qwen3.5) benches through the STANDARD arms below (`cmd_bench_cpu` / the seam's
    // `bench_vulkan` / `cmd_bench_metal`) — `SeamModel::load` drives it through the unified runner
    // (`Config::from_gguf` + `MixerW::DeltaNet`), reusing the exact same pp/tg/depth methodology
    // every other arch gets (no more qwen35-only bench arm or depth-accounting artifacts).
    // -ngl 0 (or `--dev cpu` → INFR_DEV=cpu): run on the CPU reference backend (no GPU), comparable
    // to `llama-bench -ngl 0`. llama4 benches through the standard Vulkan arm below like every
    // other model now (the paged expert cache) — only these force it onto this CPU arm.
    if matches!(backend, Backend::Cpu) {
        return cmd_bench_cpu(
            &gguf,
            tok.as_deref(),
            n_prompt,
            n_gen,
            depth,
            pg,
            reps,
            json,
            &workload_arg,
            cfg,
        );
    }
    // Metal (set by `--dev metal` or `INFR_DEV=metal`): bench the dense forward on the Metal
    // backend through the agnostic seam — same pp/tg/pg + depth methodology as the CPU arm,
    // directly comparable to `llama-bench` on the Metal build.
    if matches!(backend, Backend::Metal) {
        return cmd_bench_metal(
            &gguf,
            tok.as_deref(),
            n_prompt,
            n_gen,
            depth,
            pg,
            reps,
            json,
            &workload_arg,
            mtp,
            cfg,
        );
    }
    // `--dev VulkanN` is `device.dev` on this `cfg`, which the seam hands to
    // `VulkanBackend::new_with` when it picks the physical device; the prefill chunk
    // (`-u`/`device.ubatch`) rides the same config. Nothing to set here — straight to the seam.
    #[cfg(not(vulkan_backend))]
    {
        let _ = rep_pause;
        Err(vulkan_unavailable())
    }
    #[cfg(vulkan_backend)]
    {
        let model = infr_llama::SeamModel::load_with(&gguf, tok.as_deref(), cfg.clone())?;
        // Stamped from the loaded model's own descriptors and checked before reporting, so the
        // whole timed window is covered.
        let watch = model.weight_watch()?;
        // `--mtp`: resolve the head NOW — before the workload, the backend and every timed rep —
        // so a head `load_mtp_head` refuses fails at once with its own message instead of after
        // the whole baseline bench. A plain `infr bench` never calls it.
        let head = if mtp {
            Some(infr_llama::mtp::load_mtp_head(
                model.gguf(),
                model.config(),
            )?)
        } else {
            None
        };
        let workload = workload_arg.load(&model)?;
        let (samples, placement, device) =
            model.bench_vulkan(&workload, n_prompt, n_gen, depth, pg, reps, rep_pause)?;
        let label = if let Some((p, g)) = pg {
            format!("pg{p}+{g}")
        } else if n_gen > 0 {
            format!("tg{n_gen}")
        } else {
            format!("pp{n_prompt}")
        };
        // MTP arm: OPT-IN via `--mtp`, whose preconditions (`-n > 0`, no `--pg`, one Vulkan or
        // Metal device) `cmd_bench` refused by name before here, and whose head was resolved by
        // `load_mtp_head` above (its own refusal is the loader's error, before the timed loop).
        // With it, a self-speculative decode is measured ADDITIONALLY alongside the baseline tg
        // above (not instead: seeing the two side by side in one run is the point). Without
        // `--mtp`, the head was never loaded, `mtp` stays `None`, `print_bench_avg_mtp` falls
        // straight through to the pre-existing `print_bench_avg`, and a head-bearing model's
        // output is byte-identical to a headless one's.
        let mtp = match head {
            Some(head) => Some(bench_mtp_tg(
                &model, &head, n_prompt, depth, n_gen, reps, cfg,
            )?),
            None => None,
        };
        let tag = device
            .multi
            .as_ref()
            .map_or_else(String::new, infr_llama::BenchMulti::bench_tag);
        // Numbers measured against a mapping whose file moved under it are not numbers. Checked
        // before REPORTING rather than before running, so the whole timed window is covered.
        watch.check()?;
        print_bench_avg_mtp(
            &samples,
            &label,
            depth,
            &tag,
            reps,
            json,
            workload.label(),
            mtp.as_ref(),
            Some(&placement),
            &device,
        );
        Ok(())
    }
}

/// What [`bench_mtp_tg`] measured.
struct MtpBenchStats {
    #[cfg_attr(
        not(any(vulkan_backend, metal_backend)),
        allow(dead_code, reason = "printed by print_bench_avg_mtp on GPU builds")
    )]
    n_gen: usize,
    ts: f64,
    alpha: f64,
    draft_pct: f64,
    verify_pct: f64,
    catchup_pct: f64,
}

/// The one sentence (~10 tokens/rep) every MTP measurement decodes from, on BOTH engines
/// ([`bench_mtp_tg`] for infr, `ModelBench::MTP_PROMPT` → llama-cli `-no-cnv` for the oracle) —
/// α is content-sensitive, so cross-engine mtp ratios are only meaningful on shared
/// un-templated content. [`dg_bench_run`] builds its synthetic prompt from it too.
pub const MTP_SENTENCE: &str = "The quick brown fox jumps over the lazy dog. ";

/// The workload a bench reports for a decode of [`MTP_SENTENCE`] repeated: the MTP segment of a
/// result line, and a diffusion-gemma bench ([`dg_bench_run`]).
const SENTENCE_WORKLOAD: &str = "sentence";

/// The MTP-spec-decode measurement `infr bench --mtp` reports alongside the baseline tg rate — for
/// models whose GGUF ships an MTP head. Runs ONLY under the opt-in `--mtp` flag (plain `infr bench`
/// matches `llama-bench`, which has no MTP arm, and never loads an MTP head), on the `head` its
/// caller resolved with [`infr_llama::mtp::load_mtp_head`] BEFORE the timed baseline loop, so a
/// refused head fails there rather than after the baseline reps. Runs
/// [`infr_llama::mtp::generate_mtp_spec_vulkan_timed`] on a
/// synthetic text prompt sized to match `-p`/`-d` (the same "repeat a fixed sentence to ~N tokens"
/// convention `dg_bench_run` follows — the MTP driver takes a rendered PROMPT, not raw token ids,
/// unlike `bench_vulkan`'s dummy-id arm), once per rep (no persistent MTP session yet —
/// `docs/models/mtp.md`'s "No cross-turn reuse" limit: `generate_mtp_spec_vulkan`'s per-call fresh
/// trunk+head — so each rep re-pays the full weight upload; keep `-r` small for this arm), and
/// aggregates the per-cycle draft/verify/catchup wall time into phase shares + the accept rate
/// (alpha) via [`infr_llama::mtp::MtpTiming`].
#[cfg(any(vulkan_backend, metal_backend))]
fn bench_mtp_tg(
    model: &infr_llama::SeamModel,
    head: &infr_llama::mtp::MtpHeadWeights,
    n_prompt: usize,
    depth: usize,
    n_gen: usize,
    reps: usize,
    cfg: &Config,
) -> anyhow::Result<MtpBenchStats> {
    let want = (n_prompt + depth).max(1);
    let prompt = MTP_SENTENCE.repeat(want.div_ceil(10));
    let mut samples = Vec::with_capacity(reps.max(1));
    let mut timing = infr_llama::mtp::MtpTiming::default();
    // Backend selection mirrors the rest of the CLI: a Metal pick (`--dev metal` /
    // `INFR_DEV=metal`) routes the MTP driver onto the Apple-GPU trunk+head (issue #39 — measuring
    // Metal's accept rate needs the Metal timed path, not Vulkan's), everything else stays on
    // Vulkan. Timed fns share a signature.
    let use_metal = matches!(selected_backend(cfg)?, Backend::Metal);
    for _ in 0..reps.max(1) {
        let (stats, t) = if use_metal {
            #[cfg(metal_backend)]
            {
                infr_llama::mtp::generate_mtp_spec_metal_timed(
                    model,
                    head,
                    &prompt,
                    n_gen,
                    None,
                    |_| {},
                )?
            }
            #[cfg(not(metal_backend))]
            {
                return Err(metal_unavailable());
            }
        } else {
            #[cfg(vulkan_backend)]
            {
                infr_llama::mtp::generate_mtp_spec_vulkan_timed(
                    model,
                    head,
                    &prompt,
                    n_gen,
                    None,
                    |_| {},
                )?
            }
            #[cfg(not(vulkan_backend))]
            {
                return Err(vulkan_unavailable());
            }
        };
        // A stopped run's rate is over a reply it cut, so none is reported.
        infr_core::shutdown::ensure_not_requested()?;
        samples.push(stats.n_gen as f64 / stats.decode_secs.max(1e-9));
        timing.add(&t);
    }
    let ts = samples.iter().sum::<f64>() / samples.len().max(1) as f64;
    let (draft_pct, verify_pct, catchup_pct) = timing.phase_shares();
    Ok(MtpBenchStats {
        n_gen,
        ts,
        alpha: timing.alpha(),
        draft_pct,
        verify_pct,
        catchup_pct,
    })
}

#[cfg(any(metal_backend, test))]
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
enum MetalBenchMetric {
    Prompt,
    Decode,
    Turn,
}

#[cfg(any(metal_backend, test))]
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
struct MetalBenchShape {
    max_ctx: usize,
    depth_warm_prompt: Option<usize>,
    measured_prompt: usize,
    measured_gen: usize,
    tokens: usize,
    metric: MetalBenchMetric,
}

#[cfg(any(metal_backend, test))]
fn metal_bench_shape(
    n_prompt: usize,
    n_gen: usize,
    depth: usize,
    pg: Option<(usize, usize)>,
) -> MetalBenchShape {
    let (p_eff, g_eff) = pg.unwrap_or((n_prompt, n_gen));
    let depth_warm_prompt = (depth > 0).then_some(depth + 1);
    let (measured_prompt, measured_gen, tokens, metric) = if let Some((p, g)) = pg {
        (depth + p, g, p + g, MetalBenchMetric::Turn)
    } else if n_gen > 0 {
        (depth + 1, n_gen, n_gen, MetalBenchMetric::Decode)
    } else {
        // The runner batches all but the final prompt token. Include that frontier token so the
        // timed graph contains exactly `n_prompt` rows.
        (depth + n_prompt + 1, 0, n_prompt, MetalBenchMetric::Prompt)
    };
    MetalBenchShape {
        max_ctx: depth + p_eff.max(1) + g_eff + 16,
        depth_warm_prompt,
        measured_prompt,
        measured_gen,
        tokens,
        metric,
    }
}

/// Metal twin of [`cmd_bench_cpu`]: same pp/tg/pg + depth methodology on the Apple-GPU seam
/// backend (`SeamModel::bench_metal`). On non-macOS this arm is unreachable (the backend crate
/// compiles to nothing), so the whole body is cfg-gated.
#[expect(
    clippy::too_many_arguments,
    reason = "the shape of one bench and how to report it"
)]
fn cmd_bench_metal(
    gguf: &Path,
    tok: Option<&Path>,
    n_prompt: usize,
    n_gen: usize,
    depth: usize,
    pg: Option<(usize, usize)>,
    reps: usize,
    json: bool,
    workload: &WorkloadArg,
    mtp: bool,
    cfg: &Arc<Config>,
) -> anyhow::Result<()> {
    #[cfg(not(metal_backend))]
    {
        let _ = (
            gguf, tok, n_prompt, n_gen, depth, pg, reps, json, workload, mtp, cfg,
        );
        Err(metal_unavailable())
    }
    #[cfg(metal_backend)]
    {
        let model = infr_llama::SeamModel::load_with(gguf, tok, cfg.clone())?;
        let watch = model.weight_watch()?;
        // `--mtp`: resolve the head before the session and every timed rep (the Vulkan arm's
        // twin), so a head `load_mtp_head` refuses fails at once with its own message.
        let head = if mtp {
            Some(infr_llama::mtp::load_mtp_head(
                model.gguf(),
                model.config(),
            )?)
        } else {
            None
        };
        let workload = workload.load(&model)?;
        let shape = metal_bench_shape(n_prompt, n_gen, depth, pg);
        // ONE session for warmup + every rep: backend, uploaded weights, compiled pipelines and
        // the dequant/repack weight caches persist (each rep still measures a full prefill —
        // the depth warm resets the materialized tokens). A fresh backend per rep re-paid those
        // one-time costs inside the measurement.
        let mut sess = model.metal_session(shape.max_ctx)?;
        let device = infr_llama::BenchDevice::metal(sess.device_name());
        // One untimed warmup: build the weight caches and compile pipelines.
        let _ = model.bench_metal(&mut sess, &workload, 8, 2, true, false);
        let reuse_depth =
            depth > 0 && model.config().can_truncate_to_depth() && pg.is_none_or(|(p, _)| p > 0);
        if reuse_depth && let Some(warm_prompt) = shape.depth_warm_prompt {
            let _ = model.bench_metal(&mut sess, &workload, warm_prompt, 0, true, false)?;
        }
        let mut samples = Vec::with_capacity(reps);
        for _ in 0..reps {
            let reset_measured = if let Some(warm_prompt) = shape.depth_warm_prompt {
                if !(reuse_depth && model.bench_metal_truncate_depth(&mut sess, depth)) {
                    let _ = model.bench_metal(&mut sess, &workload, warm_prompt, 0, true, false)?;
                }
                false
            } else {
                true
            };
            let s = model.bench_metal(
                &mut sess,
                &workload,
                shape.measured_prompt,
                shape.measured_gen,
                reset_measured,
                true,
            )?;
            let secs = match shape.metric {
                MetalBenchMetric::Prompt => s.prompt_secs,
                MetalBenchMetric::Decode => s.decode_secs,
                MetalBenchMetric::Turn => s.prompt_secs + s.decode_secs,
            };
            let ts = shape.tokens as f64 / secs.max(1e-9);
            samples.push(ts);
        }
        let label = if let Some((p, g)) = pg {
            format!("pg{p}+{g}")
        } else if shape.metric == MetalBenchMetric::Decode {
            format!("tg{n_gen}")
        } else {
            format!("pp{n_prompt}")
        };
        // MTP arm: twin of the Vulkan path's arm and gated the same way — opt-in via `--mtp`
        // (preconditions refused by name before here, head resolved above), measuring the
        // self-speculative Metal decode (accept rate + phase split) alongside the baseline tg.
        // `bench_mtp_tg` reads the resolved backend (Metal here, via INFR_DEV) to route onto the
        // Metal timed driver. Without `--mtp` `mtp` stays `None` → byte-identical to a headless
        // model's run, and no MTP head is loaded.
        let mtp = match head {
            Some(head) => Some(bench_mtp_tg(
                &model, &head, n_prompt, depth, n_gen, reps, cfg,
            )?),
            None => None,
        };
        // Numbers measured against a mapping whose file moved under it are not numbers. Checked
        // before REPORTING rather than before running, so the whole timed window is covered.
        watch.check()?;
        print_bench_avg_mtp(
            &samples,
            &label,
            depth,
            " [metal]",
            reps,
            json,
            workload.label(),
            mtp.as_ref(),
            None, // Metal has no Vulkan placement ladder / submit splitter to report.
            &device,
        );
        Ok(())
    }
}

/// CPU-backend bench (`infr bench -ngl 0`): the GPU bench's pp/tg/pg metrics on the agnostic CPU
/// reference path, using `SeamModel`'s token-level timing — directly comparable to `llama-bench
/// -ngl 0`.
#[expect(
    clippy::too_many_arguments,
    reason = "the shape of one bench and how to report it"
)]
fn cmd_bench_cpu(
    gguf: &Path,
    tok: Option<&Path>,
    n_prompt: usize,
    n_gen: usize,
    depth: usize,
    pg: Option<(usize, usize)>,
    reps: usize,
    json: bool,
    workload: &WorkloadArg,
    cfg: &Arc<Config>,
) -> anyhow::Result<()> {
    let model = infr_llama::SeamModel::load_with(gguf, tok, cfg.clone())?;
    let watch = model.weight_watch()?;
    let workload = workload.load(&model)?;
    let measure_tg = pg.is_none() && n_gen > 0;
    // Each rep warms the KV to `depth` untimed and times only what follows; `bench_cpu` runs one
    // discarded warm rep first, which builds the model's CPU resident (backend, bound weights,
    // their caches and any paged arena) that every timed rep then reuses, as llama-bench's warmup.
    let samples = model.bench_cpu(&workload, n_prompt, n_gen, depth, pg, reps)?;
    let label = if let Some((p, g)) = pg {
        format!("pg{p}+{g}")
    } else if measure_tg {
        format!("tg{n_gen}")
    } else {
        format!("pp{n_prompt}")
    };
    // Numbers measured against a mapping whose file moved under it are not numbers. Checked
    // before REPORTING rather than before running, so the whole timed window is covered.
    watch.check()?;
    print_bench_avg(
        &samples,
        &label,
        depth,
        " [cpu]",
        reps,
        json,
        workload.label(),
        None,
        &infr_llama::BenchDevice::cpu(),
    );
    Ok(())
}

#[cfg(test)]
#[path = "bench_tests.rs"]
mod tests;
