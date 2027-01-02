//! `infr` CLI — `pull` / `run` / `serve`, all over the same engine + backend.
//! See docs/architecture.md "Product surface".

use clap::{Parser, Subcommand};
use infr_core::config::{
    Config, ConfigOverrides, MAX_REPEAT_LAST_N, MIN_P_RANGE, PartialConfig, TEMPERATURE_RANGE,
    TOP_P_RANGE, valid_repeat_penalty,
};
use std::sync::Arc;

mod backend;
mod chat_model;
mod cli;
mod cmd;
mod compare;
mod log_gate;
mod sampling_defaults;
mod tune_check;

#[cfg(test)]
mod embed_fixture;
#[cfg(test)]
mod test_log;

use backend::{
    Backend, dev_spec_of, metal_unavailable, parse_dev_spec, selected_backend, vulkan_unavailable,
};
use chat_model::build_chat_model;
use cli::{Cli, Cmd, TuneCmd, WorkloadArg};
use cmd::bench::{DgBenchResult, MTP_SENTENCE, cmd_bench, dg_bench_run};
use cmd::devices::cmd_devices;
use cmd::doctor::cmd_doctor;
use cmd::launch::{LaunchExit, cmd_launch};
use cmd::run::cmd_run;
use cmd::serve::{cmd_multi, cmd_serve};
use cmd::tune::cmd_tune;
#[cfg(vulkan_backend)]
use cmd::tune::{ensure_vulkan_backend, tune_backend};
use compare::{CompareOpts, StandardOpts, cmd_compare, cmd_compare_standard, cmd_compare_sweep};
use sampling_defaults::apply_model_sampling_defaults;

// ---------------------------------------------------------------------------
// Signals — the graceful GPU shutdown path (see `infr_core::shutdown`)
// ---------------------------------------------------------------------------

/// Install the `SIGINT`/`SIGTERM` handlers, once, before anything touches the GPU.
///
/// The latch is [`infr_core::shutdown::request_shutdown`]: the first signal does nothing but a
/// lock-free compare-exchange, and the engine's poll sites see it at their next submit boundary,
/// drain the GPU work already in flight, unwind, and let the backend's `Drop` destroy the device. A
/// second signal is the user saying they have given up waiting, and `infr-plat` honours it
/// immediately. Passing the latch in is what keeps `infr-plat` a leaf crate — see its docs for the
/// async-signal-safety contract this function is relying on.
///
/// Chosen over `tokio::signal` (which is in the tree via tokio's `full` feature) because most
/// subcommands, `run`, `bench` and `compare` among them, are plain synchronous code with no runtime
/// to hang a signal future off, and `serve` builds its runtime only after the model is loaded
/// (uploads = submits: a signal during LOAD must already be safe).
fn install_signal_handlers() {
    // SAFETY: `request_shutdown` is async-signal-safe: one compare-exchange on a lock-free atomic.
    // Its `debug_assert` cannot fire, since a handler passes the signal it was installed for, which
    // is never 0.
    let installed =
        unsafe { infr_plat::signal::install_handlers(infr_core::shutdown::request_shutdown) };
    if let Err(e) = installed {
        // Not fatal: the CLI runs without a handler, it just cannot drain the GPU on Ctrl-C.
        tracing::warn!(error = %e, "could not install signal handlers; Ctrl-C will not drain the GPU");
    }
}

/// The conventional exit status for a signal-terminated process, `128 + signo` (130 for `SIGINT`,
/// 143 for `SIGTERM`) — what a shell reports for a process killed by that signal, so scripts and
/// `timeout` see what they expect.
///
/// Called from `main` AFTER the subcommand has returned, i.e. after the engine has unwound and the
/// backend's `Drop` has destroyed the Vulkan device. `process::exit` here cannot strand a submit —
/// that is the whole point of doing it here and nowhere else.
fn exit_if_signalled() {
    let Some(signo) = infr_core::shutdown::shutdown_signal() else {
        return;
    };
    // Partial output the user already saw is theirs to keep — flush it.
    std::io::stdout().flush().ok();
    // The CLI's own exit notice, ordered against the stdout flush above. `writeln!`, not
    // `eprintln!`, which panics where stderr cannot be written and would change the status.
    let _ = writeln!(
        std::io::stderr(),
        "\ninfr: interrupted — GPU work drained, device released."
    );
    std::io::stderr().flush().ok();
    std::process::exit(128 + signo);
}

/// The exit status of a command that failed with `e`, for every command: a command's own
/// status where its error carries one (`infr tune check` outside tolerance), else the general
/// failure status.
fn exit_status(e: &anyhow::Error) -> u8 {
    /// What a failed command exits with unless its error says otherwise.
    const FAILURE: u8 = 1;
    if e.is::<tune_check::OutOfTolerance>() {
        tune_check::EXIT_OUT_OF_TOLERANCE
    } else {
        FAILURE
    }
}

fn main() -> std::process::ExitCode {
    // Before anything else: a render worker is this program too, and none of the rest is for it.
    infr_chat::worker::init();
    let Err(e) = run() else {
        return std::process::ExitCode::SUCCESS;
    };
    std::io::stdout().flush().ok();
    if let Some(exit) = e.downcast_ref::<LaunchExit>() {
        // The launched harness's own exit status is the command's, and no error line is printed:
        // it already said what it had to on its own streams. Everything infr owned — server,
        // engine, device — was dropped before `run` returned.
        std::process::exit(exit.code);
    }
    // Nothing can act on a report stderr does not take, and the status says it failed anyway.
    if e.is::<tune_check::OutOfTolerance>() {
        // The CLI's own exit notice, after the report it refers to is flushed.
        let _ = writeln!(std::io::stderr(), "infr: {e}");
    } else {
        // The CLI's error report, in the form a `main` returning the error prints.
        let _ = writeln!(std::io::stderr(), "Error: {e:?}");
    }
    std::process::ExitCode::from(exit_status(&e))
}

/// Write `infr.1` and `infr-<sub>[-<sub>].1` for every visible subcommand into `dir`, creating
/// `dir` when absent.
fn write_man_pages(dir: &Path) -> anyhow::Result<()> {
    use clap::CommandFactory;
    std::fs::create_dir_all(dir)
        .with_context(|| format!("creating man page directory {}", dir.display()))?;
    clap_mangen::generate_to(Cli::command(), dir)
        .with_context(|| format!("writing man pages to {}", dir.display()))?;
    Ok(())
}

fn run() -> anyhow::Result<()> {
    let cli = Cli::parse();

    // Packaging helpers (hidden): emit completions or man pages and exit before logs, signal
    // handlers, config, or the GPU are touched.
    if let Some(shell) = cli.completions {
        use clap::CommandFactory;
        shell.generate(&mut Cli::command());
        return Ok(());
    }
    if cli.man {
        use clap::CommandFactory;
        clap_mangen::Man::new(Cli::command()).render(&mut std::io::stdout())?;
        return Ok(());
    }
    if let Some(dir) = cli.man_dir {
        write_man_pages(&dir)?;
        return Ok(());
    }

    // DIAGNOSTICS GO TO STDERR, never stdout. `tracing_subscriber::fmt()` defaults to stdout, and
    // once `refactor: route library diagnostics through tracing` (a6e9131) moved the device-probe
    // and placement lines off `eprintln!` onto `tracing`, that default interleaved them with
    // PROGRAM OUTPUT — which broke every machine-readable stdout this CLI has. Concretely
    // `infr bench --json` emitted five INFO lines ahead of its `[{"avg_ts": ..}]`, so
    // `ModelBench::infr_json`'s `serde_json::from_slice` failed on every cell and a whole
    // `infr compare --sweep` printed `ERR` for all 35 rows. Same hazard for `--man`/`--completions`
    // and for anything piping `infr run`. The split is the contract: stdout = results, stderr =
    // logs.
    tracing_subscriber::fmt()
        .with_writer(log_gate::stderr_make_writer())
        // A write that fails is dropped: the subscriber's own report of it is an `eprintln!`,
        // which panics on the same stderr.
        .log_internal_errors(false)
        .with_env_filter(
            tracing_subscriber::EnvFilter::try_from_default_env().unwrap_or_else(|_| "info".into()),
        )
        .init();
    install_signal_handlers();

    let Some(cmd) = cli.cmd else {
        // arg_required_else_help covers the bare invocation; a flag-only call lands here.
        use clap::CommandFactory;
        Cli::command().print_help()?;
        return Ok(());
    };

    // THE configuration, resolved exactly once: defaults < config file < `INFR_*` < flags/`--set`.
    // It is a VALUE, threaded into the commands as an `Arc` — there is deliberately no global.
    let overrides = ConfigOverrides {
        config_path: cli.config.clone(),
        sets: cli.set.clone(),
        flags: cli_flag_layer(&cmd)?,
    };
    let cfg = Arc::new(Config::load(&overrides)?);
    publish_thread_count(&cfg);
    publish_profile_out(&cfg);
    arm_device_report(&cfg, &cmd);
    // WHICH paths a layer actually specified — the one thing a resolved `Config` cannot answer,
    // and the input the model-recommended sampling defaults need (they may only fill a knob nobody
    // named). This used to be answered by re-publishing the values into the environment and
    // probing it back; the partial is handed down directly instead. Nothing writes `INFR_*` any
    // more.
    let specified = specified_by_the_layers(&overrides)?;

    // The subcommand runs to completion (or to its abort) and EVERYTHING it owns — model, backend,
    // Vulkan device — is dropped as it returns. Only then does `exit_if_signalled` turn a latched
    // SIGINT/SIGTERM into 130/143, and it does so in preference to the abort error the unwinding
    // produced (an aborted forward reports `aborted: shutdown requested`, which is noise once we
    // are already saying "interrupted" with the right status).
    let res = dispatch(cmd, &cfg, &specified, &overrides);
    exit_if_signalled();
    res
}

/// The CLI layer's BESPOKE half: what this invocation's dedicated flags specify (`--set` is folded
/// in by `infr-core`, and loses to these).
///
/// Built before dispatch so a bad `--dev`/`--ctx` fails fast, before anything is downloaded or
/// loaded, exactly as `DeviceOpts::resolve` did.
fn cli_flag_layer(cmd: &Cmd) -> anyhow::Result<PartialConfig> {
    let mut layer = PartialConfig::default();
    match cmd {
        Cmd::Run {
            device,
            sampling,
            spec,
            rope,
            chat_template_file,
            ..
        } => {
            device.overrides(&mut layer)?;
            sampling.overrides(&mut layer);
            spec.overrides(&mut layer);
            rope.overrides(&mut layer)?;
            if let Some(path) = chat_template_file {
                layer.chat.template_file = Some(Some(path.clone()));
            }
        }
        Cmd::Serve { serve, .. } | Cmd::Launch { serve, .. } => serve.overrides(&mut layer)?,
        Cmd::Bench { device, rope, .. } => {
            device.overrides(&mut layer)?;
            rope.overrides(&mut layer)?;
            // Benchmarks decode a FIXED token count (llama-bench semantics): never stop at EOS — a
            // model that emits EOS instantly on the dummy context would otherwise report fictional
            // tok/s. `cmd_bench` used to `set_var("INFR_IGNORE_EOS", "1")` itself; as a flag-level
            // override it wins over the file and the environment just as that overwrite did.
            layer.sampling.ignore_eos = Some(true);
        }
        // `multi --ctx` is the same knob as `serve --ctx`: it lands on `device.ctx`, so `INFR_CTX`
        // and a config file's `[device] ctx` reach `infr multi` exactly as they reach `serve`.
        Cmd::Multi { ctx, .. } => {
            if let Some(c) = ctx {
                layer.device.ctx = Some(Some(parse_ctx_flag(c)?));
            }
        }
        Cmd::Tune { action } => {
            let dev = match action {
                TuneCmd::Show { dev, .. }
                | TuneCmd::List { dev, .. }
                | TuneCmd::Check { dev, .. } => dev.as_deref(),
                TuneCmd::Audit => None,
            };
            if let Some(d) = dev {
                match parse_dev_spec(d).with_context(|| format!("invalid --dev `{d}`"))? {
                    backend @ Backend::Vulkan(_) => {
                        layer.device.dev = Some(Some(dev_spec_of(&backend)));
                    }
                    _ => anyhow::bail!("`infr tune` tunes Vulkan devices; `--dev {d}` is not one"),
                }
            }
        }
        Cmd::Pull { .. } | Cmd::Devices | Cmd::Doctor { .. } | Cmd::Compare { .. } => {}
    }
    Ok(layer)
}

/// A `--ctx` value, in the size grammar (`8192`, `256k`, `50%`) `INFR_CTX` shares; a typo fails
/// fast, before anything is downloaded or loaded.
fn parse_ctx_flag(c: &str) -> anyhow::Result<infr_core::SizeSpec> {
    infr_core::parse_size(c)
        .ok_or_else(|| anyhow!("invalid --ctx `{c}` (expected e.g. 8192, 256k, or 50%)"))
}

fn dispatch(
    cmd: Cmd,
    cfg: &Arc<Config>,
    specified: &PartialConfig,
    overrides: &ConfigOverrides,
) -> anyhow::Result<()> {
    match cmd {
        Cmd::Pull { model } => cmd_pull(&model, cfg),
        Cmd::Devices => cmd_devices(cfg),
        Cmd::Doctor { json } => cmd_doctor(json, cfg),
        Cmd::Tune { action } => cmd_tune(&action, cfg),
        Cmd::Run {
            model,
            message,
            diffusion_visual,
            ..
        } => cmd_run(
            &model,
            message.as_deref(),
            &diffusion_visual,
            cfg,
            specified,
        ),
        Cmd::Serve {
            models,
            addr,
            parallel,
            ..
        } => cmd_serve(&models, &addr, parallel, cfg, specified),
        Cmd::Launch {
            harness,
            model,
            port,
            parallel,
            bin,
            harness_args,
            ..
        } => cmd_launch(
            harness,
            &model,
            port,
            parallel,
            bin.as_deref(),
            &harness_args,
            cfg,
            specified,
        ),
        Cmd::Multi {
            models,
            addr,
            parallel,
            ..
        } => cmd_multi(&models, &addr, parallel, cfg, specified),
        Cmd::Bench {
            model,
            n_prompt,
            n_gen,
            depth,
            pg,
            reps,
            ngl,
            json,
            workload,
            rep_pause_ms,
            mtp,
            ..
        } => cmd_bench(
            &model,
            n_prompt,
            n_gen,
            depth,
            pg,
            reps,
            ngl,
            json,
            workload,
            rep_pause_ms,
            mtp,
            cfg,
        ),
        Cmd::Compare {
            models,
            sweep,
            standard,
            format,
            out_dir,
            host_label,
            llama_build_type,
            json_out,
            sweep_depth,
            dev,
            ngl,
            threads,
            reps,
            ubatch,
            ctx,
            gen_tokens,
            turns,
            llama_bench,
        } => {
            let common = CompareOpts {
                dev: &dev,
                ngl,
                threads,
                reps,
                ubatch,
                llama_bench: &llama_bench,
                format,
                out_dir: out_dir.as_deref(),
                host_label: host_label.as_deref(),
                llama_build_type: llama_build_type.as_deref(),
            };
            if standard {
                cmd_compare_standard(
                    &models,
                    &StandardOpts {
                        common,
                        depths: &ctx,
                        gen_tokens,
                        turns: &turns,
                        json_out: json_out.as_deref(),
                    },
                    cfg,
                    overrides,
                )
            } else if sweep {
                cmd_compare_sweep(&models, sweep_depth, &common, cfg, overrides)
            } else {
                let [model] = models.as_slice() else {
                    anyhow::bail!(
                        "compare without --sweep or --standard takes ONE model (got {}); pass \
                         --sweep or --standard for the multi-model runs",
                        models.len()
                    );
                };
                cmd_compare(model, &ctx, gen_tokens, &turns, &common, cfg, overrides)
            }
        }
    }
}

use anyhow::{Context, anyhow};
use std::path::{Path, PathBuf};

/// Which paths some LAYER actually specified — the question a resolved [`Config`] cannot answer,
/// because it is all values and no provenance (`sampling.temp == 0.0` cannot tell `--temp 0` from
/// "nobody said anything", and the difference decides whether the model's recommended sampling
/// applies).
///
/// Re-derives the layers through their PURE halves (re-reading the config file, which is why
/// this is not on any hot path), so nothing is printed twice: `Config::load` already emitted the
/// file's unknown-key warnings, the diagnostics announcement and any `--set`-shadowed-by-a-flag
/// warning.
///
/// PERMANENT. It used to feed the transitional env bridge; now it is threaded straight
/// into the commands that need provenance — [`apply_model_sampling_defaults`] (the model's
/// recommended sampler may only fill a knob NO layer named) and `cmd_run`'s `max_new` default
/// (diffusion-gemma wants a different fallback from the autoregressive one). Nothing publishes
/// `INFR_*` any more.
fn specified_by_the_layers(overrides: &ConfigOverrides) -> anyhow::Result<PartialConfig> {
    use infr_core::config::{ConfigLayer, cli as cfg_cli, file as cfg_file};
    let mut layers = PartialConfig::default();
    if let Some(path) = cfg_file::discover(overrides.config_path.as_deref())? {
        let text = std::fs::read_to_string(&path)
            .with_context(|| format!("config file {}", path.display()))?;
        layers.merge(cfg_file::parse_str(&text, &path)?.0);
    }
    layers.merge(ConfigLayer::env()?);
    layers.merge(cfg_cli::parse_reporting(overrides)?.0);
    Ok(layers)
}

/// `-t`/`--threads` → rayon's global thread pool.
///
/// PERMANENT, unlike the deleted transitional env bridge: `device.threads` is not an `INFR_*`
/// knob — it only ever comes from the flag or the config file, and configures rayon's global pool
/// directly via [`rayon::ThreadPoolBuilder::build_global`] instead of mutating the process
/// environment (which would race C library reads of `TZ` in `infr-plat::localtime`). Must run
/// before any parallel work spins the pool up, hence: in `main`.
fn publish_thread_count(cfg: &Config) {
    if let Some(t) = cfg.device.threads.or_else(default_thread_count)
        && let Err(e) = rayon::ThreadPoolBuilder::new()
            .num_threads(t)
            .build_global()
    {
        tracing::warn!(
            threads = t,
            error = %e,
            "could not configure rayon's global thread pool"
        );
    }
}

/// The thread count when `-t` is unset: one per PHYSICAL core where [`infr_plat::cpu`] can count
/// them and SMT doubles the logical count, else `None` — rayon's own default, every logical
/// processor. The CPU backend's spin pool runs a worker per thread, and two spinning on one core's
/// hyperthreads contend rather than help (see `physical_cores` for the measurement). An inherited
/// `RAYON_NUM_THREADS` is the user's explicit choice and is left alone.
fn default_thread_count() -> Option<usize> {
    if std::env::var_os("RAYON_NUM_THREADS").is_some() {
        return None;
    }
    let logical = std::thread::available_parallelism().ok()?.get();
    infr_plat::cpu::physical_cores().filter(|&cores| cores < logical)
}

/// `prof.out` → the profiler runtime's report destination.
///
/// PERMANENT, like [`publish_thread_count`] and unlike the deleted transitional env bridge:
/// `infr-prof-rt` writes its JSON from a C `atexit` hook that has no receiver and no config to
/// borrow, and it cannot depend on `infr-core` to fetch one (the dependency runs the other way).
/// So the resolved value is PUSHED into the reporter here, once, in `main` — a value handed
/// across an API boundary, not laundered through the environment. `None` leaves the reporter on
/// stderr only, exactly as an unset `INFR_PROF_OUT` did.
fn publish_profile_out(cfg: &Config) {
    infr_prof_rt::set_profile_out(cfg.prof.out.as_deref());
}

/// `prof.ops` → the profiler runtime's exit report, armed here once for every backend, so a run
/// that times nothing (Metal without `prof.metal_device_time`, a decode that only replays) says so
/// at exit instead of printing nothing. Pushed for the same reason as [`publish_profile_out`].
fn arm_device_report(cfg: &Config, cmd: &Cmd) {
    if wants_device_report(cfg, cmd) {
        infr_prof_rt::arm_device_report();
    }
}

/// Whether [`arm_device_report`] arms: `prof.ops` is on and `cmd` can run a model in this process
/// ([`runs_a_model`]). A command that cannot would report "nothing timed" about work it never
/// meant to do.
fn wants_device_report(cfg: &Config, cmd: &Cmd) -> bool {
    cfg.prof.ops && runs_a_model(cmd)
}

/// Does `cmd` run model forwards in this process? `compare` does not here: its `infr bench`
/// children report for themselves (each to its own per-model `prof.out` path via
/// `compare::ModelBench::bench_command`), while an armed parent with no in-process model would
/// print a false empty report and write an empty `prof.out`. Its one in-process run, a
/// diffusion-gemma model's, arms the report itself (`compare::ModelBench::dg_infr`) and writes to
/// the parent's `prof.out` without colliding with any child's per-model path.
fn runs_a_model(cmd: &Cmd) -> bool {
    match cmd {
        Cmd::Run { .. }
        | Cmd::Serve { .. }
        | Cmd::Launch { .. }
        | Cmd::Multi { .. }
        | Cmd::Bench { .. } => true,
        Cmd::Tune { action } => match action {
            TuneCmd::Check { .. } => true,
            TuneCmd::Show { .. } | TuneCmd::List { .. } | TuneCmd::Audit => false,
        },
        Cmd::Pull { .. } | Cmd::Devices | Cmd::Doctor { .. } | Cmd::Compare { .. } => false,
    }
}

/// Is `path` a usable LOCAL model: an existing regular FILE whose extension is `.gguf`
/// (case-insensitive)? A directory, a wrong-extension file, or a missing path is NOT local — the
/// gate that keeps `resolve` from treating a cwd entry that merely collides with an `org/repo` ref
/// as the model, and from sending a typo'd local path to a confusing network pull. Split out so the
/// classification is unit-testable without the network.
fn is_local_gguf(path: &Path) -> bool {
    path.is_file()
        && path
            .extension()
            .is_some_and(|e| e.eq_ignore_ascii_case("gguf"))
}

/// Is `path` a local Hugging Face model directory: an existing directory holding a `config.json`?
/// `infr_gguf::Gguf::open` reads such a directory (safetensors weights plus the tokenizer files).
/// Requiring the `config.json` keeps a cwd directory that merely shares an `org/repo` ref's name
/// from being taken for the model.
fn is_local_hf_dir(path: &Path) -> bool {
    path.is_dir() && path.join("config.json").is_file()
}

/// Resolve a model arg to (gguf_path, optional tokenizer_json_path).
/// Accept a path to a `.gguf` FILE, a Hugging Face model DIRECTORY (see [`is_local_hf_dir`]), or an
/// `org/repo[:quant]` HuggingFace ref resolved via infr-hub. The tokenizer is the
/// `tokenizer.json` beside the GGUF if present, else `None` → derived from the GGUF's embedded
/// vocab (HF Hub blobs are content-addressed with no sidecar). A directory takes no sidecar: its
/// `tokenizer.json` is already what its metadata was built from, the way a converted GGUF's is.
fn resolve(model: &str, cfg: &Config) -> anyhow::Result<(PathBuf, Option<PathBuf>)> {
    let p = Path::new(model);
    if is_local_hf_dir(p) {
        return Ok((PathBuf::from(model), None));
    }
    let gguf = if is_local_gguf(p) {
        PathBuf::from(model)
    } else {
        // Not an existing `.gguf` file → treat as an HF ref. A ref parse failure here means the arg
        // is neither: give a message that names both cases (a typo'd local path, or a directory /
        // non-`.gguf` file that happens to exist) instead of a bare parse error dressed as a
        // network pull.
        match infr_hub::ModelRef::parse(model) {
            Ok(r) => infr_hub::ensure(&r, cfg).with_context(|| format!("resolving `{model}`"))?,
            Err(e) if p.exists() => {
                anyhow::bail!(
                    "`{model}` exists but is not a `.gguf` file — pass a path to a `.gguf`, or an \
                     `org/repo[:quant]` HuggingFace ref ({e})"
                );
            }
            Err(e) => {
                anyhow::bail!(
                    "`{model}` is not a `.gguf` file and not a valid `org/repo[:quant]` ref ({e})"
                );
            }
        }
    };
    // A repo without a GGUF resolves to its snapshot as a model directory, which takes no sidecar
    // for the reason above.
    if gguf.is_dir() {
        return Ok((gguf, None));
    }
    let tok = gguf
        .parent()
        .map(|d| d.join("tokenizer.json"))
        .filter(|p| p.exists());
    Ok((gguf, tok))
}

fn cmd_pull(model: &str, cfg: &Config) -> anyhow::Result<()> {
    let r = infr_hub::ModelRef::parse(model)
        .with_context(|| format!("invalid model reference `{model}`"))?;
    // `pull` checks HF for the repo's latest commit and updates a stale cache (run/serve stay
    // cache-first via `ensure`). Offline → falls back to the cached copy.
    let path = infr_hub::ensure_latest(&r, cfg).with_context(|| format!("pulling `{model}`"))?;
    // print-ok: program OUTPUT — the `infr devices` / `infr resolve` listing users pipe.
    println!("{}", path.display());
    Ok(())
}

use std::io::{IsTerminal, Write as _};

#[cfg(test)]
#[path = "main_tests.rs"]
mod tests;
