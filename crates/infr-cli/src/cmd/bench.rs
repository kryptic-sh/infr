//! `infr bench`.

use crate::*;

/// Benchmark prefill (pp) or decode (tg) tok/s with the same -p/-n/-d/-r interface as
/// `llama-bench`, so `infr bench` and `llama-bench` are directly comparable: by default it feeds
/// `llama-bench`'s workload (random ids everywhere, the decode included), which matters on a
/// routed-expert model, where the ids choose the experts (`infr_llama::BenchWorkload`).
/// `prefill_chunk` policy for the prefill batching (the engine's real path).
#[expect(
    clippy::too_many_arguments,
    reason = "one parameter per `infr bench` flag"
)]
pub(crate) fn cmd_bench(
    model: &str,
    n_prompt: usize,
    n_gen: usize,
    depth: usize,
    pg: Option<String>,
    reps: usize,
    ngl: usize,
    json: bool,
    workload: Option<String>,
    cfg: &Arc<Config>,
) -> anyhow::Result<()> {
    // `--dev`/`-u`/`-t` reached the engine before the model loads: `--dev` through this `cfg`
    // (which `VulkanBackend::new_with` reads its device pick off), `-u` through
    // INFR_UBATCH, `-t` through RAYON_NUM_THREADS. So `--dev metal`/`--dev cpu` route here exactly
    // like a raw `INFR_DEV=metal`/`INFR_DEV=cpu` invocation.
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
    let workload_arg = workload
        .as_deref()
        .map(WorkloadArg::parse)
        .transpose()?
        .unwrap_or(WorkloadArg::LlamaBench);
    let (gguf, tok) = resolve(model, cfg)?;
    // Stamped before the model loads and checked before any arm reports, so the timed window is
    // covered end to end. Each sub-bench arm below stamps its own for the same reason.
    let watch = infr_llama::WeightWatch::open_model(&gguf)?;
    // ONE backend reader shared with `cmd_run`/`cmd_serve` ([`selected_backend`], METAL > CPU >
    // Vulkan) — bench used to read CPU before METAL, disagreeing with run/serve. `-ngl 0` is bench's
    // own extra "force the CPU reference backend" gate (llama-bench semantics), so it wins first.
    let backend = if ngl == 0 {
        Backend::Cpu
    } else {
        selected_backend(cfg)?
    };
    // diffusion-gemma (Phase 4/D, docs/models/diffusion-gemma.md): llama-bench has no diffusion mode, so
    // `infr bench` measures infr's OWN decode shape (block prefill + canvas denoise, see
    // `cmd_bench_diffusion_gemma`'s doc) instead of routing through the AR pp/tg arms below.
    if infr_llama::diffusion::is_diffusion_gemma(&gguf) {
        if let Some(w) = &workload {
            anyhow::bail!(
                "diffusion-gemma bench feeds its own repeated sentence (its sampler needs real \
                 text); --workload {w} does not apply to it"
            );
        }
        let metal = matches!(backend, Backend::Metal);
        let cpu = matches!(backend, Backend::Cpu);
        return cmd_bench_diffusion_gemma(
            &gguf,
            tok.as_deref(),
            n_prompt,
            n_gen,
            depth,
            pg,
            reps,
            cpu,
            metal,
            json,
            cfg,
        );
    }
    // qwen35 (Qwen3.5) benches through the STANDARD arms below (`cmd_bench_cpu` / the seam's
    // `bench_vulkan` / `cmd_bench_metal`) — `SeamModel::load` drives it through the unified runner
    // (`Config::from_gguf` + `MixerW::DeltaNet`), reusing the exact same pp/tg/depth methodology
    // every other arch gets (no more qwen35-only bench arm or depth-accounting artifacts).
    // -ngl 0 (or `--dev cpu` → INFR_DEV=cpu): run on the CPU reference backend (no GPU), comparable to
    // `llama-bench -ngl 0`. llama4 benches through the standard Vulkan arm below like every other
    // model now (the paged expert cache) — only these force it onto this CPU arm.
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
    // Metal (set by `--dev metal` or `INFR_DEV=metal`): bench the dense forward on the Metal backend
    // through the agnostic seam — same pp/tg/pg + depth methodology as the CPU arm, directly
    // comparable to `llama-bench` on the Metal build.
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
            cfg,
        );
    }
    // `--dev VulkanN` is `device.dev` on this `cfg`, which the seam hands to
    // `VulkanBackend::new_with` when it picks the physical device; the prefill chunk
    // (`-u`/`device.ubatch`) rides the same config. Nothing to set here — straight to the seam.
    let model = infr_llama::SeamModel::load_with(&gguf, tok.as_deref(), cfg.clone())?;
    let workload = workload_arg.load(&model)?;
    let (samples, placement) = model.bench_vulkan(&workload, n_prompt, n_gen, depth, pg, reps)?;
    let label = if let Some((p, g)) = pg {
        format!("pg{p}+{g}")
    } else if n_gen > 0 {
        format!("tg{n_gen}")
    } else {
        format!("pp{n_prompt}")
    };
    // MTP arm (issue #33, phase 4 — perf-bottleneck visibility): a model that ships an MTP head
    // gets its self-speculative decode measured ADDITIONALLY alongside the baseline tg above (not
    // instead — `36 t/s vs 100 t/s baseline` is the whole point of this pass being visible in one
    // run). Only when there's a decode length to measure (`-n > 0`) and no `--pg` (that's a
    // combined ingest+reply shape the MTP arm doesn't have an equivalent for). Models without a
    // head take the exact path above unchanged — `mtp` stays `None`, `print_bench_avg_mtp` falls
    // straight through to the pre-existing `print_bench_avg` line.
    let mtp = if infr_llama::mtp::mtp_enabled()
        && pg.is_none()
        && n_gen > 0
        && model.config().n_layer_nextn > 0
    {
        Some(bench_mtp_tg(&model, n_prompt, depth, n_gen, reps, cfg)?)
    } else {
        None
    };
    // Numbers measured against a mapping whose file moved under it are not numbers. Checked
    // before REPORTING rather than before running, so the whole timed window is covered.
    watch.check()?;
    print_bench_avg_mtp(
        &samples,
        &label,
        depth,
        "",
        reps,
        json,
        workload.label(),
        mtp.as_ref(),
        Some(&placement),
    );
    Ok(())
}

/// The MTP-spec-decode measurement `infr bench` reports alongside the baseline tg rate (issue #33,
/// phase 4) — for models whose GGUF ships an MTP head. Runs
/// [`infr_llama::mtp::generate_mtp_spec_vulkan_timed`] on a synthetic text prompt sized to match
/// `-p`/`-d` (the same "repeat a fixed sentence to ~N tokens" convention used below —
/// the MTP driver takes a rendered PROMPT, not raw token ids, unlike `bench_vulkan`'s dummy-id
/// arm), once per rep (no persistent MTP session yet — `docs/models/mtp.md`'s "No cross-turn reuse"
/// limit: `generate_mtp_spec_vulkan`'s per-call fresh trunk+head — so each rep re-pays the full weight
/// upload; keep `-r` small for this arm), and aggregates the per-cycle draft/verify/catchup wall
/// time into phase shares + the accept rate (alpha) via [`infr_llama::mtp::MtpTiming`].
struct MtpBenchStats {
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
/// un-templated content.
pub(crate) const MTP_SENTENCE: &str = "The quick brown fox jumps over the lazy dog. ";

/// The workload a bench reports for a decode of [`MTP_SENTENCE`] repeated: the MTP segment of a
/// result line, and a diffusion-gemma bench ([`dg_bench_run`]).
const SENTENCE_WORKLOAD: &str = "sentence";

fn bench_mtp_tg(
    model: &infr_llama::SeamModel,
    n_prompt: usize,
    depth: usize,
    n_gen: usize,
    reps: usize,
    cfg: &Config,
) -> anyhow::Result<MtpBenchStats> {
    let head = infr_llama::mtp::load_mtp_head(model.gguf(), model.config())?;
    let want = (n_prompt + depth).max(1);
    let prompt = MTP_SENTENCE.repeat(want.div_ceil(10));
    let mut samples = Vec::with_capacity(reps.max(1));
    let mut timing = infr_llama::mtp::MtpTiming::default();
    // Backend selection mirrors the rest of the CLI: a Metal pick (`--dev metal` / `INFR_DEV=metal`)
    // routes the MTP driver onto the Apple-GPU trunk+head (issue #39 — measuring Metal's accept rate
    // needs the Metal timed path, not Vulkan's), everything else stays on Vulkan. Timed fns share a
    // signature.
    let use_metal = matches!(selected_backend(cfg)?, Backend::Metal);
    for _ in 0..reps.max(1) {
        let (stats, t) = if use_metal {
            #[cfg(target_os = "macos")]
            {
                infr_llama::mtp::generate_mtp_spec_metal_timed(
                    model,
                    &head,
                    &prompt,
                    n_gen,
                    None,
                    |_| {},
                )?
            }
            #[cfg(not(target_os = "macos"))]
            {
                anyhow::bail!("the Metal MTP bench (INFR_DEV=metal) requires macOS");
            }
        } else {
            infr_llama::mtp::generate_mtp_spec_vulkan_timed(
                model,
                &head,
                &prompt,
                n_gen,
                None,
                |_| {},
            )?
        };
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

/// [`print_bench_avg`] plus the optional MTP segment: `mtp` is `None` for every model without a
/// head (or `-pg`/`-n 0` bench calls), in which case this is BYTE-IDENTICAL to the pre-MTP output
/// (falls straight through to `print_bench_avg`) — the "no new flags, unchanged output" guarantee
/// for non-MTP models.
#[expect(
    clippy::too_many_arguments,
    reason = "one parameter per part of the result line"
)]
fn print_bench_avg_mtp(
    samples: &[f64],
    label: &str,
    depth: usize,
    // Backend tag passed through to the no-MTP fallback (" [metal]" / " [cpu]" / "") — PR #42
    // routed cmd_bench_metal here and the hardcoded "" silently dropped its " [metal]" tag.
    suffix: &str,
    reps: usize,
    json: bool,
    workload: &str,
    mtp: Option<&MtpBenchStats>,
    placement: Option<&infr_llama::BenchPlacement>,
) {
    let Some(m) = mtp else {
        print_bench_avg(
            samples, label, depth, suffix, reps, json, workload, placement,
        );
        return;
    };
    let avg = samples.iter().sum::<f64>() / samples.len().max(1) as f64;
    let ratio = m.ts / avg.max(1e-9);
    if json {
        // print-ok: program OUTPUT — an `infr bench` result line (`--json` shape included).
        println!("{}", bench_json_line(samples, workload, Some(m), placement));
        return;
    }
    let d = if depth > 0 {
        format!(" @ d{depth}")
    } else {
        String::new()
    };
    // print-ok: program OUTPUT — an `infr bench` result line (`--json` shape included).
    println!(
        "{label}{d}: {avg:.1} t/s | mtp{}: {:.1} t/s ({ratio:.2}x, alpha={:.2}, draft {:.0}% verify {:.0}% catchup {:.0}%, workload {SENTENCE_WORKLOAD})  ({reps} reps{}){}{}",
        m.n_gen, m.ts, m.alpha, m.draft_pct, m.verify_pct, m.catchup_pct,
        spread_note(samples, avg),
        placement_note(placement),
        workload_note(workload),
    );
}

/// `infr bench --json`'s one output line, as a string — the SINGLE place the machine-readable
/// shape is built, so both the plain and the MTP printer emit the same contract and it can be
/// parsed in a test.
///
/// **The contract this holds:** a one-element array whose object starts with `avg_ts`, matching
/// `llama-bench -o json` closely enough that `ModelBench::infr_json` (and any user script) reads
/// it with `[0]["avg_ts"]`. Everything else is ADDITIVE — `reps_ts`, `workload` and the placement
/// fields — so adding a field can never break a reader. It must also be the ONLY thing on stdout:
/// `main` pins the tracing subscriber to stderr for exactly this reason.
fn bench_json_line(
    samples: &[f64],
    workload: &str,
    mtp: Option<&MtpBenchStats>,
    placement: Option<&infr_llama::BenchPlacement>,
) -> String {
    let avg = samples.iter().sum::<f64>() / samples.len().max(1) as f64;
    let reps_ts: Vec<String> = samples.iter().map(|s| format!("{s:.2}")).collect();
    let mtp_fields = match mtp {
        Some(m) => format!(
            ", \"mtp_ts\": {:.2}, \"mtp_ratio\": {:.4}, \"alpha\": {:.4}, \"draft_pct\": {:.1}, \"verify_pct\": {:.1}, \"catchup_pct\": {:.1}, \"mtp_workload\": \"{SENTENCE_WORKLOAD}\"",
            m.ts,
            m.ts / avg.max(1e-9),
            m.alpha,
            m.draft_pct,
            m.verify_pct,
            m.catchup_pct
        ),
        None => String::new(),
    };
    let place = match placement {
        Some(p) => {
            // A dense model has no expert placement to report, so the keys are ABSENT there
            // rather than zeroed — `experts_paged: 0` would read as "measured, all resident".
            let experts = match p.expert_layers {
                0 => String::new(),
                n => format!(
                    ", \"experts_paged\": {}, \"expert_layers\": {n}",
                    p.experts_paged
                ),
            };
            let kv_k = infr_core::decode_spec::block_spec(p.kv_k).name;
            let kv_v = infr_core::decode_spec::block_spec(p.kv_v).name;
            format!(
                ", \"ubatch\": {}, \"ubatch_pinned\": {}, \"kv_k\": {}, \"kv_v\": {}, \"submit_cap\": {}{experts}",
                p.ubatch,
                p.ubatch_pinned,
                serde_json::Value::from(kv_k),
                serde_json::Value::from(kv_v),
                p.submit_cap
            )
        }
        None => String::new(),
    };
    format!(
        "[{{\"avg_ts\": {avg:.2}{mtp_fields}, \"reps_ts\": [{}], \"workload\": {}{place}}}]",
        reps_ts.join(", "),
        serde_json::Value::from(workload),
    )
}

/// The ` [workload llama-bench]` fragment every `infr bench` result line ends with: a figure
/// measured on one workload does not compare with one measured on another
/// (`infr_llama::BenchWorkload`).
fn workload_note(workload: &str) -> String {
    format!(" [workload {workload}]")
}

/// How the reps SPREAD, as `min-max` t/s plus the peak-to-peak percentage of the mean — the half
/// of a benchmark result an average deletes.
///
/// See docs/perf/benchmarking.md, "Run-to-run spread and the bench warmup": on this hardware a
/// prefill average is reproducible to a few percent and a single leg can be 9% off, so an average
/// alone cannot tell a real 3% win from noise. The spread can, and it costs nothing to print — the
/// samples are already in hand. Empty/one-sample input gives an empty string (nothing to say).
fn spread_note(samples: &[f64], avg: f64) -> String {
    if samples.len() < 2 {
        return String::new();
    }
    let lo = samples.iter().copied().fold(f64::INFINITY, f64::min);
    let hi = samples.iter().copied().fold(f64::NEG_INFINITY, f64::max);
    format!(
        ", {lo:.1}-{hi:.1}, spread {:.1}%",
        (hi - lo) / avg.max(1e-9) * 100.0
    )
}

/// The `[ubatch N, kv <fmt>, submit unlimited]` (or `kv <k>/<v>` when K and V differ) fragment
/// `infr bench` appends so a throughput number can be attributed later — see
/// [`infr_llama::BenchPlacement`] for why these and not others — plus, for an MoE model,
/// `experts paged N/M`: a run that pages its experts is several times slower and used to be
/// indistinguishable from a resident one (`docs/internals/disk-streaming.md` §3.8).
/// Empty for the CPU/Metal arms, which have no Vulkan placement to report.
fn placement_note(p: Option<&infr_llama::BenchPlacement>) -> String {
    let Some(p) = p else {
        return String::new();
    };
    let experts = match p.expert_layers {
        0 => String::new(),
        n => format!(", experts paged {}/{n}", p.experts_paged),
    };
    let kv_k = infr_core::decode_spec::block_spec(p.kv_k).name;
    let kv_v = infr_core::decode_spec::block_spec(p.kv_v).name;
    let kv = if kv_k == kv_v {
        kv_k.to_string()
    } else {
        format!("{kv_k}/{kv_v}")
    };
    format!(
        " [ubatch {}{}, kv {kv}, submit {}{experts}]",
        p.ubatch,
        if p.ubatch_pinned { " pinned" } else { "" },
        if p.submit_cap == 0 {
            "unlimited".to_string()
        } else {
            format!("split/{}", p.submit_cap)
        },
    )
}

/// Shared bench-result reporter: average the per-rep t/s samples and print either the JSON shape
/// (`[{"avg_ts": ..}]`, llama-bench-comparable) or `label[ @ dN][tag]: X t/s (N reps)`, both
/// naming the workload. One implementation for the dense-CPU / qwen35 bench tails (they
/// previously each had a copy).
///
/// Both shapes carry the per-rep spread and — on Vulkan — the [`infr_llama::BenchPlacement`] the
/// run settled on. The JSON keeps `avg_ts` as its first key and only ADDS fields, so
/// `llama-bench -o json` consumers (including this CLI's own `ModelBench::infr_json`) are
/// unaffected.
#[expect(
    clippy::too_many_arguments,
    reason = "one parameter per part of the result line"
)]
fn print_bench_avg(
    samples: &[f64],
    label: &str,
    depth: usize,
    tag: &str,
    reps: usize,
    json: bool,
    workload: &str,
    placement: Option<&infr_llama::BenchPlacement>,
) {
    let avg = samples.iter().sum::<f64>() / samples.len().max(1) as f64;
    if json {
        // print-ok: program OUTPUT — an `infr bench` result line (`--json` shape included).
        println!("{}", bench_json_line(samples, workload, None, placement));
    } else {
        let d = if depth > 0 {
            format!(" @ d{depth}")
        } else {
            String::new()
        };
        // print-ok: program OUTPUT — an `infr bench` result line (`--json` shape included).
        println!(
            "{label}{d}{tag}: {avg:.1} t/s  ({reps} reps{}){}{}",
            spread_note(samples, avg),
            placement_note(placement),
            workload_note(workload),
        );
    }
}

#[cfg(any(target_os = "macos", test))]
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
enum MetalBenchMetric {
    Prompt,
    Decode,
    Turn,
}

#[cfg(any(target_os = "macos", test))]
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
struct MetalBenchShape {
    max_ctx: usize,
    depth_warm_prompt: Option<usize>,
    measured_prompt: usize,
    measured_gen: usize,
    tokens: usize,
    metric: MetalBenchMetric,
}

#[cfg(any(target_os = "macos", test))]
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
    cfg: &Arc<Config>,
) -> anyhow::Result<()> {
    #[cfg(not(target_os = "macos"))]
    {
        let _ = (
            gguf, tok, n_prompt, n_gen, depth, pg, reps, json, workload, cfg,
        );
        anyhow::bail!("metal bench requires macOS");
    }
    #[cfg(target_os = "macos")]
    {
        let watch = infr_llama::WeightWatch::open_model(gguf)?;
        let model = infr_llama::SeamModel::load_with(gguf, tok, cfg.clone())?;
        let workload = workload.load(&model)?;
        let shape = metal_bench_shape(n_prompt, n_gen, depth, pg);
        // ONE session for warmup + every rep: backend, uploaded weights, compiled pipelines and
        // the dequant/repack weight caches persist (each rep still measures a full prefill —
        // the depth warm resets the materialized tokens). A fresh backend per rep re-paid those
        // one-time costs inside the measurement.
        let mut sess = model.metal_session(shape.max_ctx)?;
        // One untimed warmup: build the weight caches and compile pipelines.
        let _ = model.bench_metal(&mut sess, &workload, 8, 2, true, false);
        let reuse_depth =
            depth > 0 && model.config().can_truncate_to_depth() && pg.is_none_or(|(p, _)| p > 0);
        if reuse_depth {
            if let Some(warm_prompt) = shape.depth_warm_prompt {
                let _ = model.bench_metal(&mut sess, &workload, warm_prompt, 0, true, false)?;
            }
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
        // MTP arm (issue #33/#39): twin of the Vulkan path's arm — a model shipping an MTP head
        // gets its self-speculative Metal decode (accept rate + phase split) measured alongside the
        // baseline tg above. `bench_mtp_tg` reads the resolved backend (Metal here, via INFR_DEV) to
        // route onto the Metal timed driver. Models without a head keep `mtp = None` → byte-identical.
        let mtp = if infr_llama::mtp::mtp_enabled()
            && pg.is_none()
            && n_gen > 0
            && model.config().n_layer_nextn > 0
        {
            Some(bench_mtp_tg(&model, n_prompt, depth, n_gen, reps, cfg)?)
        } else {
            None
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
        );
        Ok(())
    }
}

/// CPU-backend bench (`infr bench -ngl 0`): the GPU bench's pp/tg/pg metrics on the agnostic CPU
/// reference path, using `SeamModel`'s token-level timing — directly comparable to `llama-bench -ngl 0`.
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
    let watch = infr_llama::WeightWatch::open_model(gguf)?;
    let model = infr_llama::SeamModel::load_with(gguf, tok, cfg.clone())?;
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
    );
    Ok(())
}

/// Aggregated result of one diffusion-gemma decode measurement (Phase 4/E,
/// `docs/models/diffusion-gemma.md`): the same numbers `cmd_bench_diffusion_gemma` prints, factored out of
/// [`dg_bench_run`] so the compare arm (`ModelBench::dg_infr`) can read them directly instead of
/// scraping this command's own stdout. `pp_ts`/`gen_ts`/`parallel_ts`/`steps` are already averaged
/// over `reps`; `last_np`/`last_ng` are the LAST rep's actual prompt/gen token counts (matches
/// every other bench arm's "label from the last rep" convention).
pub(crate) struct DgBenchResult {
    pp_ts: f64,
    /// n_gen / decode_secs — end-to-end, THIS run's own step count. NOT apples-to-apples across
    /// implementations (entropy-bound step counts are content/impl-sensitive) — see the compare
    /// arm's dg-step/dg-e2e comment for why `parallel_ts` is the metric that ratio is built on.
    pub(crate) gen_ts: f64,
    /// canvas_length * steps / decode_secs — the in-step-parallel rate: the number that reflects
    /// actual forward-pass work regardless of how many steps the entropy-bound sampler took.
    /// Directly comparable to llama.cpp's own `llama-diffusion-cli` "in-step parallel N tok/s".
    pub(crate) parallel_ts: f64,
    pub(crate) steps: f64,
    last_np: usize,
    last_ng: usize,
}

/// Core diffusion-gemma decode loop (Phase 4, `docs/models/diffusion-gemma.md`): drives
/// `crate::diffusion::diffusion_generate` directly over a persistent
/// `DiffusionGemmaSession` — the SAME primitive
/// `DiffusionGemmaChat::generate` (run/serve) uses — rather than going through the generic
/// `ChatModel::generate`, because bench needs the step/block counts `GenStats` alone doesn't carry.
/// Used by BOTH `cmd_bench_diffusion_gemma` (prints the result) and `ModelBench::dg_infr` (Phase
/// 4/E, the `compare`/`compare --sweep` DG arm — reads the result directly instead of shelling out
/// to `infr bench` and parsing its printed text, which is what every OTHER arch's compare arm does
/// via `infr bench --json`; DG's bench has no `--json` support for the per-step fields).
///
/// `-p P`/`-d D` behave like every other bench arm: `D` extra prompt tokens are prefilled UNTIMED
/// first, then `P` more (an exact-prefix extension of the same real-text token sequence — see the
/// in-body comment on why NOT the AR arms' random dummy ids) through the SAME session — its
/// reuse forwards only the new `P` suffix, so `prompt_secs` times exactly that, matching the
/// `-d`/`-p` split every other arch's bench reports. `-n N` then times the block-diffusion decode of
/// N tokens (`ceil(N / canvas_length)` whole canvas blocks — a `-n 64` request still denoises a
/// full `canvas_length`-token canvas per step, so besides the naive "committed tokens / decode
/// secs" rate this also reports the oracle's own "in-step parallel" rate
/// (`canvas_length * steps / decode_secs`, see the reference runs captured in
/// `docs/models/diffusion-gemma.md`) — the number that actually reflects how much forward-pass work ran.
/// `-n 0` measures prefill only (pp, like every other arch's `-n 0`).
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
pub(crate) fn dg_bench_run(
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
    // Phase D: the Metal DG session (macOS only — see the `one_rep!` dispatch below). `cpu` wins
    // if both are set (matches `cmd_run`/`cmd_serve`'s precedence).
    metal: bool,
    ecfg: &Arc<Config>,
) -> anyhow::Result<DgBenchResult> {
    use infr_llama::diffusion::{diffusion_generate, EbConfig};
    let model = infr_llama::SeamModel::load_with(gguf, tok, ecfg.clone())?;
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
    // instruction-tuned model: entropy never settled — `INFR_PROF_DIFFUSION_TRACE=1` showed it oscillating
    // (not monotonically falling) with acceptance stuck near 1/256 for dozens of steps — so infr
    // rode the full step cap on EVERY block while the fork, decoding the SAME text but templated,
    // converged normally. Render the identical single-user-turn template `cmd_run`/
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
            let long_text =
                "The quick brown fox jumps over the lazy dog. ".repeat((depth + p_eff) / 4 + 8);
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
    // Untimed pipeline-warmup tokens: NOT a prefix of the timed sequence (reversed), so the
    // timed prefill still re-prefills from scratch after the prefix-diff — the warmup only
    // pre-compiles the lazily-built pipelines, exactly like the AR bench arms' untimed warmup
    // (a cold DG prefill measured 26 t/s vs 1424 t/s warm — all one-time compile).
    let warm_ids: Vec<u32> = full_ids[..8.min(full_ids.len())]
        .iter()
        .rev()
        .copied()
        .collect();

    for _ in 0..reps.max(1) {
        macro_rules! one_rep {
            ($sess:expr) => {{
                let mut sess = $sess;
                sess.prefill(&model, &warm_ids)?; // untimed pipeline warmup (see warm_ids)
                if depth > 0 {
                    sess.prefill(&model, &dummy(depth))?; // untimed depth warm
                }
                if n_gen == 0 {
                    // pp-only: no canvas denoise, just the timed prefill (matches every other
                    // arch's `-n 0` meaning).
                    let t0 = std::time::Instant::now();
                    sess.prefill(&model, &dummy(depth + p_eff))?;
                    let secs = t0.elapsed().as_secs_f64();
                    pps.push(p_eff as f64 / secs.max(1e-9));
                    last_np = p_eff;
                } else {
                    let result = diffusion_generate(
                        &mut sess,
                        &model,
                        &dummy(depth + p_eff),
                        canvas_len,
                        vocab,
                        &eos_ids,
                        &eb,
                        n_gen,
                        seed,
                        max_ctx,
                        None,
                        None,
                        None, // benchmark: no request to abort
                    )?;
                    pps.push(p_eff as f64 / result.stats.prompt_secs.max(1e-9));
                    gens.push(result.stats.n_gen as f64 / result.stats.decode_secs.max(1e-9));
                    parallel_v.push(
                        (canvas_len * result.steps) as f64 / result.stats.decode_secs.max(1e-9),
                    );
                    steps_v.push(result.steps as f64);
                    last_np = p_eff;
                    last_ng = result.stats.n_gen;
                }
            }};
        }
        if cpu {
            one_rep!(model.diffusion_gemma_cpu_session(max_ctx));
        } else if metal {
            // Phase D: Metal DG session, macOS only — the non-macOS build still compiles this
            // arm (errors clearly at runtime instead), matching every other INFR_METAL arm.
            #[cfg(target_os = "macos")]
            {
                one_rep!(model.diffusion_gemma_metal_session(max_ctx)?);
            }
            #[cfg(not(target_os = "macos"))]
            {
                anyhow::bail!("the Metal backend is only available on macOS");
            }
        } else {
            one_rep!(model.diffusion_gemma_vulkan_session(max_ctx)?);
        }
    }

    let avg = |v: &[f64]| v.iter().sum::<f64>() / v.len().max(1) as f64;
    Ok(DgBenchResult {
        pp_ts: avg(&pps),
        gen_ts: avg(&gens),
        parallel_ts: avg(&parallel_v),
        steps: avg(&steps_v),
        last_np,
        last_ng,
    })
}

/// diffusion-gemma bench (Phase 4, `docs/models/diffusion-gemma.md`): llama-bench has no diffusion mode
/// (no llama.cpp comparison possible via `llama-bench` — this is infr-only reporting; `infr
/// compare`'s DG arm instead shells `llama-diffusion-cli` from the fork directly, see
/// `ModelBench::llama_diffusion`), so this drives [`dg_bench_run`] and formats its result. See
/// `dg_bench_run`'s doc comment for the -p/-n/-d semantics.
#[expect(
    clippy::too_many_arguments,
    reason = "the shape of one bench and how to report it"
)]
fn cmd_bench_diffusion_gemma(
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
    let watch = infr_llama::WeightWatch::open_model(gguf)?;
    let r = dg_bench_run(
        gguf, tok, n_prompt, n_gen, depth, reps, None, cpu, metal, cfg,
    )?;
    // Numbers measured against a mapping whose file moved under it are not numbers. Checked
    // before REPORTING rather than before running, so the whole timed window is covered.
    watch.check()?;
    let tag = if cpu {
        " [cpu]"
    } else if metal {
        " [metal]"
    } else {
        ""
    };
    if json {
        let a = if n_gen > 0 { r.gen_ts } else { r.pp_ts };
        // print-ok: program OUTPUT — an `infr bench` result line (`--json` shape included).
        println!("[{{\"avg_ts\": {a:.2}, \"workload\": \"{SENTENCE_WORKLOAD}\"}}]");
    } else if n_gen > 0 {
        // print-ok: program OUTPUT — an `infr bench` result line (`--json` shape included).
        println!(
            "pp{}: {:.1} t/s | gen{}: {:.1} t/s (end-to-end) | {:.1} steps | in-step parallel {:.1} t/s{tag}  ({reps} reps){}",
            r.last_np, r.pp_ts, r.last_ng, r.gen_ts, r.steps, r.parallel_ts,
            workload_note(SENTENCE_WORKLOAD),
        );
    } else {
        // print-ok: program OUTPUT — an `infr bench` result line (`--json` shape included).
        println!(
            "pp{}: {:.1} t/s{tag}  ({reps} reps){}",
            r.last_np,
            r.pp_ts,
            workload_note(SENTENCE_WORKLOAD),
        );
    }
    Ok(())
}

#[cfg(test)]
#[path = "bench_tests.rs"]
mod tests;
