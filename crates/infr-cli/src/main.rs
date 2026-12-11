//! `infr` CLI — `pull` / `run` / `serve`, all over the same engine + backend.
//! See docs/architecture.md "Product surface".

use clap::{Parser, Subcommand};
use infr_core::config::{Config, ConfigOverrides, PartialConfig, TEMPERATURE_RANGE, TOP_P_RANGE};
use std::sync::Arc;

mod tune_check;

#[derive(Parser)]
#[command(
    name = "infr",
    version,
    about = "Pure-Rust, Vulkan-first LLM inference engine"
)]
#[command(arg_required_else_help = true)]
struct Cli {
    #[command(subcommand)]
    cmd: Option<Cmd>,

    /// Config file (TOML) — skips the default lookup, and is an ERROR if the path does not exist.
    /// Unset: the first existing of `./infr.toml`, `$XDG_CONFIG_HOME/infr/config.toml`,
    /// `~/.config/infr/config.toml` (an absent file is a no-op). Precedence, later wins:
    /// defaults < file < `INFR_*` env < flags.
    #[arg(long, value_name = "PATH", global = true)]
    config: Option<PathBuf>,

    /// Set one config field: `--set kernels.vulkan.tune.attn_flash.splits=2`. Repeatable. The path
    /// is the CONFIG path (the same one the TOML file uses), never the `INFR_*` name — they are not
    /// 1:1. ADDITIVE to the dedicated flags: where both name the same field the dedicated flag wins
    /// and says so; the same path twice, or an unknown path, is an error.
    #[arg(long = "set", value_name = "PATH=VALUE", global = true)]
    set: Vec<String>,

    /// Print shell completions to stdout and exit (packaging helper).
    #[arg(long, value_enum, value_name = "SHELL", hide = true)]
    completions: Option<CompletionShell>,

    /// Print the man page (troff) to stdout and exit (packaging helper).
    #[arg(long, hide = true)]
    man: bool,
}

/// Shells `--completions` can generate for: clap_complete's five core shells plus nushell
/// (separate generator crate). Mirrors gpur's packaging-helper flags.
#[derive(Debug, Clone, Copy, PartialEq, Eq, clap::ValueEnum)]
enum CompletionShell {
    Bash,
    Zsh,
    Fish,
    Powershell,
    Elvish,
    Nushell,
}

impl CompletionShell {
    fn generate(self, cmd: &mut clap::Command) {
        use clap_complete::Shell;
        let out = &mut std::io::stdout();
        match self {
            CompletionShell::Bash => clap_complete::generate(Shell::Bash, cmd, "infr", out),
            CompletionShell::Zsh => clap_complete::generate(Shell::Zsh, cmd, "infr", out),
            CompletionShell::Fish => clap_complete::generate(Shell::Fish, cmd, "infr", out),
            CompletionShell::Powershell => {
                clap_complete::generate(Shell::PowerShell, cmd, "infr", out)
            }
            CompletionShell::Elvish => clap_complete::generate(Shell::Elvish, cmd, "infr", out),
            CompletionShell::Nushell => {
                clap_complete::generate(clap_complete_nushell::Nushell, cmd, "infr", out)
            }
        }
    }
}

/// The backend selected for a forward. Produced by the ONE decision function [`resolve_backend`]
/// (from `--dev` + whatever `device.dev` the other layers carry) and by the ONE reader
/// [`selected_backend`] (from the resolved [`Config`] alone) — so `--dev`,
/// [`DeviceOpts::overrides`] and every command's backend funnel (`run`/`serve`/`bench`) can never
/// disagree on the pick. Nothing publishes `INFR_DEV` back into the environment; the CLI
/// layer of the `Config` is the whole delivery mechanism.
#[derive(Debug, Clone, PartialEq, Eq)]
enum Backend {
    /// A Vulkan GPU. `Some("Vulkan1")` pins a device (carried as `device.dev`); `None` =
    /// the default "first discrete GPU, else device 0".
    Vulkan(Option<String>),
    /// The Apple GPU (`device.dev = "metal"` / `INFR_DEV=metal`).
    Metal,
    /// The CPU reference backend (`device.dev = "cpu"` / `INFR_DEV=cpu`).
    Cpu,
}

/// The INHERITED half of the device decision, so the backend DECISION
/// ([`resolve_backend`]/[`selected_backend`]) is a pure, unit-testable function of its inputs rather
/// than a scatter of ad-hoc `std::env::var` reads with drifting precedence.
///
/// `device.dev` is the SINGLE device-selection knob (`INFR_DEV`, or `[device] dev` in the config
/// file, same grammar as `--dev`); it reaches this struct through the resolved [`Config`]
/// rather than through a direct `std::env::var`. The old `INFR_METAL=1`/`INFR_CPU=1` flags were
/// removed cleanly (no aliases) — use `INFR_DEV=metal`/`cpu`.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
struct BackendEnv {
    /// The device spec (`VulkanN`/`metal`/`cpu`), if non-empty.
    dev: Option<String>,
}

impl BackendEnv {
    /// The device spec the resolved config carries. The empty-string filter is this consumer's
    /// policy and stays here (the config layer keeps the raw spec, because `infr-vulkan`'s
    /// `resolve_infr_dev_index` tolerates an empty value and this parser does not).
    fn from_cfg(cfg: &Config) -> Self {
        Self {
            dev: cfg.device.dev.clone().filter(|s| !s.trim().is_empty()),
        }
    }
}

/// Parse a device spec (from `--dev` OR `INFR_DEV`) — the ONE grammar: a Vulkan GPU
/// (`Vulkan0`/`Vulkan1`/…), `metal`, or `cpu`, case-insensitive. The original casing is preserved
/// for the Vulkan spec (the deep reader re-parses it). Errors carry only the "expected forms" tail;
/// the caller wraps it with which source (`--dev` vs `INFR_DEV`) was bad.
fn parse_dev_spec(d: &str) -> anyhow::Result<Backend> {
    let lower = d.trim().to_ascii_lowercase();
    if lower.starts_with("vulkan") {
        Ok(Backend::Vulkan(Some(d.trim().to_string())))
    } else if lower == "metal" {
        Ok(Backend::Metal)
    } else if lower == "cpu" {
        Ok(Backend::Cpu)
    } else {
        anyhow::bail!("expected a Vulkan GPU like `Vulkan0`/`Vulkan1`, `metal`, or `cpu`");
    }
}

/// The SINGLE backend decision, shared by `--dev` resolution and the per-command readers.
///
/// Precedence (mirrors how `--ctx`/`-u`/`-t` relate to their envs): the `--dev` flag > the
/// `INFR_DEV` env (SAME grammar/parser as `--dev`) > the default (`Vulkan(None)` = first discrete
/// GPU, else device 0). A garbage `--dev`/`INFR_DEV` errors early. The legacy `INFR_METAL`/`INFR_CPU`
/// flags were removed cleanly — they are no longer read; `INFR_DEV=metal`/`cpu` replaces them.
fn resolve_backend(dev: Option<&str>, env: BackendEnv) -> anyhow::Result<Backend> {
    // 1. an explicit `--dev` flag wins outright.
    if let Some(d) = dev {
        return parse_dev_spec(d).with_context(|| format!("invalid --dev `{d}`"));
    }
    // 2. `INFR_DEV` — the device-selection env, same grammar as `--dev`.
    if let Some(d) = env.dev.as_deref() {
        return parse_dev_spec(d).with_context(|| format!("invalid INFR_DEV `{d}`"));
    }
    // 3. default: the first discrete Vulkan GPU.
    Ok(Backend::Vulkan(None))
}

/// The backend the resolved [`Config`] selects — the ONE reader precedence for `run`/`serve`/
/// `bench`'s backend funnels. Equivalent to `resolve_backend(None, BackendEnv::from_cfg(cfg))`: an
/// explicit `--dev` already won inside the config fold (the CLI layer beats the env layer), so the
/// `None` arg is right, but a garbage `INFR_DEV`/`[device] dev` DOES surface here.
fn selected_backend(cfg: &Config) -> anyhow::Result<Backend> {
    resolve_backend(None, BackendEnv::from_cfg(cfg))
}

/// The `device.dev` spelling for a parsed [`Backend`] — the inverse of [`parse_dev_spec`], and the
/// value `--dev` contributes to the CLI config layer. That layer is now the ONLY route to
/// `infr-vulkan`'s device pick: it takes `cfg.device.dev` off the `Arc<Config>` it is constructed
/// with, so nothing re-publishes `INFR_DEV` any more.
fn dev_spec_of(backend: &Backend) -> String {
    match backend {
        Backend::Vulkan(Some(d)) => d.clone(),
        // Unreachable from `parse_dev_spec` (it always carries the spec) — spelled out so a future
        // parser change cannot silently publish the wrong device.
        Backend::Vulkan(None) => "vulkan".to_string(),

        Backend::Metal => "metal".to_string(),
        Backend::Cpu => "cpu".to_string(),
    }
}

/// Total-order comparison of two f64 ratios for the sweep's worst-first ranking. `total_cmp` never
/// panics (unlike `partial_cmp().unwrap()`) and puts any NaN at the `Greater` end, so a malformed
/// subprocess-JSON value can't abort the whole sweep summary. Ascending order = worst ratio first.
fn nan_safe_ratio_cmp(a: f64, b: f64) -> std::cmp::Ordering {
    a.total_cmp(&b)
}

/// The shared device/config flags for `run`/`serve`/`bench`. Every field is a knob the engine
/// resolves from the layered [`Config`], so this struct is a FRONT-END:
/// [`overrides`](DeviceOpts::overrides) turns the flags into the CLI config layer (they used to be
/// laundered through the process environment with `std::env::set_var`).
///
/// The unified `--dev` matches llama.cpp: a Vulkan GPU (`Vulkan0`/`Vulkan1`/…), `metal`, or `cpu`,
/// case-insensitive. This is the fix for `--dev metal`/`--dev cpu` being silent no-ops on
/// `run`/`serve` (they only honoured `INFR_METAL`/`INFR_CPU` before).
#[derive(clap::Args)]
struct DeviceOpts {
    /// Device for the forward: a Vulkan GPU (`Vulkan0`/`Vulkan1`/…), `metal` (Apple GPU), or `cpu`
    /// (reference backend). Case-insensitive; matches llama.cpp's --dev. Unset = the first discrete
    /// Vulkan GPU, else device 0.
    #[arg(long)]
    dev: Option<String>,
    /// Context window in tokens (`8192`, `256k`, or `50%` of the free-VRAM KV capacity). Config
    /// `device.ctx` / INFR_CTX. Default: the model's trained context, clamped to VRAM.
    #[arg(long, value_name = "TOKENS")]
    ctx: Option<String>,
    /// Physical batch = tokens per forward = the prefill chunk (matches llama-bench -ub). Config
    /// `device.ubatch` / INFR_UBATCH. Unset = the engine's adaptive chunk policy.
    #[arg(long, visible_alias = "ub", short = 'u', value_name = "N")]
    ubatch: Option<usize>,
    /// CPU threads (matches llama-bench -t). Config `device.threads`; published as
    /// RAYON_NUM_THREADS (rayon has no other input). Unset = one per physical core where the
    /// platform reports it (Windows), else every logical core.
    #[arg(long, short = 't', value_name = "N")]
    threads: Option<usize>,
}

impl DeviceOpts {
    /// Fold the flags into the CLI config layer. Called once, up front, before the model loads (so
    /// the resolved `Config` — and the `RAYON_NUM_THREADS` publication that rides on it — lands
    /// before any parallel work spins the rayon pool up or the session seam builds a backend).
    ///
    /// PRECEDENCE, unchanged: an explicit `--dev` OVERRIDES an inherited `INFR_DEV` because the CLI
    /// layer beats the env layer in the fold; an UNSET `--dev` specifies nothing, so the inherited
    /// `INFR_DEV` (or `[device] dev`) survives, and with neither the default is "first discrete GPU,
    /// else device 0". `--dev`/`INFR_DEV` share the ONE parser ([`parse_dev_spec`],
    /// `vulkan*`/`metal`/`cpu`, case-insensitive) and a garbage `--dev` still fails fast
    /// here, before anything is loaded. The deprecated `INFR_METAL`/`INFR_CPU` are still not
    /// written and still not read.
    fn overrides(&self, layer: &mut PartialConfig) -> anyhow::Result<()> {
        if let Some(d) = self.dev.as_deref() {
            let backend = parse_dev_spec(d).with_context(|| format!("invalid --dev `{d}`"))?;
            layer.device.dev = Some(Some(dev_spec_of(&backend)));
        }
        // `--ctx` shares the size grammar (`8192`, `256k`, `50%`) with INFR_CTX; a typo fails fast
        // here (the check `cmd_serve` used to own).
        if let Some(c) = &self.ctx {
            layer.device.ctx = Some(Some(parse_ctx_flag(c)?));
        }
        // `-u 0` stays "adaptive": the value is carried verbatim and the seam's `ubatch_rows`
        // filters `v > 0`, exactly as it did when this was published as INFR_UBATCH=0. Likewise
        // RAYON_NUM_THREADS=0 falls back to all cores in rayon.
        //
        // `ubatch_specified` is the OTHER half of the knob (see `seam::ubatch_rows`'s doc):
        // passing `-u` at all pins the chunk height, which is what disables the dense placement
        // sweeps — including for `-u 0`, where the value itself is unusable. That used to be
        // carried by the mere PRESENCE of the published `INFR_UBATCH`; the flag layer has to say
        // so explicitly now.
        if let Some(u) = self.ubatch {
            layer.device.ubatch = Some(Some(u));
            layer.device.ubatch_specified = Some(true);
        }
        if let Some(t) = self.threads {
            layer.device.threads = Some(Some(t));
        }
        Ok(())
    }
}

/// The shared SAMPLING flags for `run`/`serve` — the sibling of [`DeviceOpts`]. Same front-end
/// pattern: every field is a `sampling.*` config knob (`INFR_TEMP`/`INFR_TOP_K`/`INFR_TOP_P`/
/// `INFR_SEED`/`INFR_MAX_NEW`/`INFR_NO_THINK`) that the decode loop resolves, so
/// [`overrides`](SamplingOpts::overrides) fills the CLI config layer instead of writing the envs.
///
/// NOT on `bench`: bench pins greedy so its numbers are deterministic, so exposing sampling there
/// would be misleading. On `serve` these are the SERVER DEFAULTS — a per-request OpenAI field
/// (`temperature`/`top_p`/…) still overrides them via `GenParams::from_request`.
///
/// The layer is resolved BEFORE `apply_model_sampling_defaults` (which only fills a knob no layer
/// specified), so a flag the user passed wins and the rest fall back to the chat defaults.
#[derive(clap::Args)]
struct SamplingOpts {
    /// Sampling temperature (0 = greedy/argmax). Config `sampling.temp` / INFR_TEMP. Default: the
    /// model's recommended value (arch-family table, then any generation_config.json beside the
    /// model, then the GGUF's own `general.sampling.*` keys)
    /// — e.g. 0.6 for Qwen3, 1.0 for Gemma; 0.6 fallback. The startup banner prints the effective
    /// value.
    #[arg(long, value_name = "T")]
    temp: Option<f32>,
    /// Top-k: keep only the k most-likely tokens (0 = keep all). Config `sampling.top_k` /
    /// INFR_TOP_K. Default: model-recommended (e.g. 20 for Qwen3, 64 for Gemma, off for Llama).
    #[arg(long = "top-k", value_name = "K")]
    top_k: Option<usize>,
    /// Top-p (nucleus): keep the smallest set whose probability mass ≥ p. Config `sampling.top_p` /
    /// INFR_TOP_P. Default: model-recommended (e.g. 0.95 for Qwen3/Gemma, 0.9 for Llama).
    #[arg(long = "top-p", value_name = "P")]
    top_p: Option<f32>,
    /// RNG seed for reproducible sampling. Config `sampling.seed` / INFR_SEED. Unset = seeded from
    /// the clock.
    #[arg(long, value_name = "N")]
    seed: Option<u64>,
    /// Max tokens to generate per reply. Config `sampling.max_new` / INFR_MAX_NEW. (No short flag:
    /// `-n` is taken by bench's `--n-gen` and serve's `--parallel`.)
    #[arg(long = "max-new", value_name = "N")]
    max_new: Option<usize>,
    /// Force reasoning OFF for models that emit `<think>` (config `sampling.no_think` /
    /// INFR_NO_THINK=1). Thinking is on by default where the template supports it.
    #[arg(long = "no-think", conflicts_with = "think")]
    no_think: bool,
    /// Force reasoning ON, overriding an inherited INFR_NO_THINK (`sampling.no_think = false`).
    #[arg(long)]
    think: bool,
}

impl SamplingOpts {
    /// Fold the passed flags into the CLI config layer. Only a flag the user actually set specifies
    /// anything, so an unset knob is left for the file/env layers, `apply_model_sampling_defaults`,
    /// or the reader default — in that order.
    fn overrides(&self, layer: &mut PartialConfig) {
        if let Some(t) = self.temp {
            layer.sampling.temp = Some(t);
        }
        if let Some(k) = self.top_k {
            layer.sampling.top_k = Some(k);
        }
        if let Some(p) = self.top_p {
            layer.sampling.top_p = Some(p);
        }
        if let Some(s) = self.seed {
            layer.sampling.seed = Some(Some(s));
        }
        if let Some(m) = self.max_new {
            layer.sampling.max_new = Some(m);
        }
        // `--no-think`/`--think` are mutually exclusive (clap `conflicts_with`); each maps to the
        // existing INFR_NO_THINK grammar (`=1` off, `=0`/unset on — see infr-chat template.rs),
        // which the bridge re-publishes verbatim.
        if self.no_think {
            layer.sampling.no_think = Some(true);
        } else if self.think {
            layer.sampling.no_think = Some(false);
        }
    }
}

/// What `infr tune check` scores a device against. One variant today: clap derives the flag's
/// accepted values, its help and its usage error from this enum, so another reference is
/// another variant here.
#[derive(Clone, Copy, Debug, PartialEq, Eq, clap::ValueEnum)]
enum Against {
    /// The CPU backend's reference mode, the one reference every GPU is held to.
    CpuReference,
}

/// `infr tune` actions.
#[derive(Subcommand)]
enum TuneCmd {
    /// The device, the key the tuning table matches it by, the rows that matched, then every
    /// parameter's value and the level it came from (default, a table row, the tuning file, or a
    /// config / environment / command-line setting). Settles the last-level cache figure
    /// (`device.llc_bytes`), running the bandwidth sweep once if no setting, row or kept
    /// measurement gives it.
    Show {
        /// Vulkan device (`Vulkan0`, `Vulkan1`, …). Unset = the default device.
        #[arg(long)]
        dev: Option<String>,
        /// Print JSON instead of text.
        #[arg(long)]
        json: bool,
    },
    /// Every tunable parameter (of `family`, if given): kind, declared range, qualifier axis, the
    /// default rule, and its value on the device.
    List {
        /// Only this family (`gemv_sg`, `attn_flash`, …).
        family: Option<String>,
        /// Vulkan device (`Vulkan0`, `Vulkan1`, …). Unset = the default device.
        #[arg(long)]
        dev: Option<String>,
    },
    /// Score a Vulkan device, with the tuning in effect (table rows, tuning file, `INFR_TUNE`,
    /// `--set`), against the CPU reference on `model`, and say whether it is within the model's
    /// rows of the GPU tolerance table (docs/testing/gpu-tolerance.md). For a changed tuning parameter
    /// or a new driver: the same evaluation the `gpu_seam_tolerance_*` tests run, without the
    /// test suite.
    ///
    /// The CPU reference generates greedily from the gate's prompts, the device is fed the same
    /// tokens in each of the model's gate configurations (the shipped kernels, and for a
    /// quantized model the same with the int8-activation kernels off, which is the sensitive
    /// check), and the logits at every position are held to the model's rows: first rows,
    /// batched prefill and decode. Then the device's own greedy decode (chained and replayed) is
    /// held to its per-token path bit for bit, and its tokens to the reference outside near
    /// ties. The reference itself always runs under the shipped defaults, so a setting that
    /// changes its arithmetic (a KV format) shows as a distance.
    ///
    /// Each gate configuration is an edit on top of your settings, and writes over the ones it
    /// is about (the int8 kernel switches, the prefill chunk height, the KV format): the report
    /// says, per configuration, which of your settings it ran without.
    ///
    /// Only a model with rows in the table can be checked; any other is an error, never a pass.
    /// The rows are found by the GGUF's file name and nothing else: a renamed file, or another
    /// quantizer's file under the same name, is scored against rows measured on a different
    /// file. The report names the row it matched and what the file says of itself, and a file
    /// whose weights are float where the rows are of a quantized file (or the reverse) is
    /// refused. A model with no row is refused before anything is downloaded when its file name
    /// is known from the reference (a path, a cached model, an explicit `.gguf` selector); a
    /// quant selector of a repository not yet in the cache is fetched first.
    ///
    /// stdout carries the table, or with `--json` one document: `against`, `model`, `row`,
    /// `file`, `device`, `tune_hash`, `pass`, `runs` (each `config`, `class`, `overridden` and
    /// `checks`: `phase`, `metric`, `measured`, `limit` (`at_most` | `at_least`), `bound`,
    /// `pass`), `greedy` (the same shape), `failures` (every crossed limit, described) and
    /// `not_exercised` (what a pass does not cover on this device and model). Progress goes to
    /// stderr (`RUST_LOG=debug` adds every prompt's values).
    ///
    /// Exit status: 0 within tolerance, 3 outside it, 1 when the check could not run, 2 on a
    /// usage error; 101 is a panic, a bug in infr.
    Check {
        /// The model to score on: a path to a `.gguf` or an `org/repo[:quant]` reference, as
        /// `infr run` takes it.
        model: String,
        /// What the device is scored against.
        #[arg(long, value_enum, default_value = "cpu-reference")]
        against: Against,
        /// Vulkan device (`Vulkan0`, `Vulkan1`, …). Unset = the default device.
        #[arg(long)]
        dev: Option<String>,
        /// Print JSON instead of text.
        #[arg(long)]
        json: bool,
    },
    /// Audit the built-in Vulkan tuning table (`table.toml`) against the built-in device
    /// fixtures: warn on redundant row entries that already equal the resolved default, and on
    /// non-default values set by two or more rows whose generic default should be reviewed. Runs
    /// offline without opening any Vulkan device.
    Audit,
}

#[derive(Subcommand)]
enum Cmd {
    /// Download + cache a model (`org/repo[:quant]` from HuggingFace, or a path to a `.gguf`). A
    /// repo with no GGUF is fetched as its safetensors model directory.
    Pull { model: String },
    /// List the Vulkan GPUs infr can see — index, name, type, VRAM — marking the device the
    /// default (no `--dev`) path binds. The index is the `--dev VulkanN` / `INFR_DEV` handle; CPU
    /// devices (llvmpipe, lavapipe) are not listed and take no index. Reports each device's
    /// external-memory extensions (GPU↔GPU / dma-buf feasibility) and its last-level cache
    /// figure (`device.llc_bytes`) where a setting, a table row or a kept measurement gives it,
    /// without opening the device; `infr tune show` measures a device that has none.
    Devices,
    /// The per-device Vulkan kernel tuning parameters: which value each one has on a device and
    /// where it came from (`show`), every parameter with its range and default rule (`list`),
    /// whether the device is still within tolerance of the CPU reference with them (`check`), or
    /// an offline audit of the built-in tuning table (`audit`).
    Tune {
        #[command(subcommand)]
        action: TuneCmd,
    },
    /// Interactive terminal chat (auto-pulls if missing).
    Run {
        model: String,
        /// Optional one-shot message (otherwise drop into a REPL).
        message: Option<String>,
        /// Live per-denoise-step canvas view (diffusion-gemma models only). Bare `--diffusion-visual`
        /// (or `=1`) draws it when stdout is a tty; `=force` draws it anyway, for scripted
        /// verification against piped stdout. CLI presentation only — NOT a `Config` field, so it
        /// never reaches the forward.
        #[arg(
            long = "diffusion-visual",
            value_name = "MODE",
            num_args = 0..=1,
            default_missing_value = "1",
            default_value = "",
            env = "INFR_DIFFUSION_VISUAL",
            hide_env = true
        )]
        diffusion_visual: String,
        #[command(flatten)]
        device: DeviceOpts,
        #[command(flatten)]
        sampling: SamplingOpts,
    },
    /// Start the OpenAI-compatible HTTP API (auto-pulls if missing).
    Serve {
        model: String,
        #[arg(long, default_value = "127.0.0.1:8080")]
        addr: String,
        /// Concurrent generation slots (llama-server's `-np`). N requests generate at once, each
        /// with its own KV cache, taking turns on the GPU at token granularity; the (N+1)'th queues.
        ///
        /// Each slot owns a full KV cache, so the DEFAULT per-slot context is the VRAM-fit window
        /// divided by N: the N slots together stay inside the same VRAM budget one slot is held to,
        /// and raising `-np` can never OOM a box that `-np 1` fit. The visible cost is a smaller
        /// per-request window. Pass `--ctx` to pin the per-slot window instead (then `N * ctx` must
        /// fit, and the Vulkan budget guard will say so if it doesn't).
        /// `--np` is accepted as an alias (llama-server spells this `-np`; clap shorts are a single
        /// character, so `-n` is the short form and `--np` the familiar long one).
        ///
        /// Unset means ONE slot, which gives a single request the whole VRAM-fit context window.
        /// Concurrency is opt-in: a default above 1 divides that window N ways for every user,
        /// including the ones serving a single request at a time, and `infr multi` already spells
        /// the same flag with the same default. `Option` (rather than a `default_value_t`) so the
        /// CPU/Metal/diffusion serialised backends can tell an EXPLICIT `--parallel` (worth a "no
        /// multi-slot engine, ignored" note) from the default (silent).
        #[arg(long = "parallel", visible_alias = "np", short = 'n', value_name = "N")]
        parallel: Option<usize>,
        /// `--ctx` here is the PER-SLOT window (divided from the VRAM fit by `--parallel` when
        /// unset); see the shared `DeviceOpts` flags below.
        #[command(flatten)]
        device: DeviceOpts,
        /// Sampling flags are the SERVER DEFAULTS — a per-request OpenAI field still overrides them.
        #[command(flatten)]
        sampling: SamplingOpts,
    },
    /// Host SEVERAL models at once, each pinned to a physical GPU, on ONE OpenAI-compatible server
    /// (routed by model name). Data-parallel multi-device serving: `infr multi qwen@Vulkan0
    /// gemma@Vulkan1` runs the two models concurrently on the two GPUs — a request naming a model is
    /// dispatched to the generator on that model's device. Each spec is `MODEL[@VulkanN]` (a `.gguf`
    /// path or an `org/repo[:quant]` HF ref, optionally with a device suffix); omit `@VulkanN` to
    /// round-robin the specs across the enumerated Vulkan devices. Vulkan seam only (the concurrent
    /// engine) — `INFR_DEV=cpu`/`INFR_DEV=metal`/diffusion-gemma models aren't hosted here.
    Multi {
        /// Model specs `MODEL[@VulkanN]`, one per hosted model. At least one; devices without a
        /// suffix are assigned round-robin over the enumerated GPUs.
        #[arg(num_args = 1.., required = true, value_name = "MODEL[@VulkanN]")]
        models: Vec<String>,
        #[arg(long, default_value = "127.0.0.1:8080")]
        addr: String,
        /// Concurrent generation slots PER MODEL (each slot owns a full KV cache on that model's
        /// device). Defaults to 1: the iGPU shares system RAM and the demo hosts small models, so a
        /// modest per-model default keeps two models on two devices well inside memory. The
        /// cross-model concurrency (one request per model at once, on different GPUs) is what proves
        /// the device pool; raise this to add within-model concurrency.
        #[arg(
            long = "parallel",
            visible_alias = "np",
            short = 'n',
            default_value_t = 1,
            value_name = "N"
        )]
        parallel: usize,
        /// Per-slot context window (shared size grammar `8192`/`256k`/`50%`); applies to every hosted
        /// model. Unset = each model's VRAM-fit default on its own device.
        #[arg(long, value_name = "CTX")]
        ctx: Option<String>,
    },
    /// Benchmark prefill/decode tok/s — same interface as llama.cpp's `llama-bench` (-p/-n/-d/-r),
    /// so the two are directly comparable. Prefill (pp) when -n 0; decode (tg) when -p 0.
    Bench {
        model: String,
        /// Prompt tokens to process (prefill). pp throughput = n_prompt / time.
        #[arg(short = 'p', long = "n-prompt", default_value_t = 512)]
        n_prompt: usize,
        /// Tokens to generate (decode). tg throughput = n_gen / time. Set -p 0 to measure decode.
        #[arg(short = 'n', long = "n-gen", default_value_t = 0)]
        n_gen: usize,
        /// Context depth pre-filled (untimed) before measuring — matches llama-bench -d.
        #[arg(short = 'd', long = "n-depth", default_value_t = 0)]
        depth: usize,
        /// Combined prompt+gen turn `P,G` (matches llama-bench -pg): time ingesting P tokens THEN
        /// generating G; throughput = (P+G)/time. Models one coding-agent turn (read a file/tool
        /// result, then emit a reply). Overrides -p/-n when set.
        #[arg(long = "pg")]
        pg: Option<String>,
        /// Repetitions (reported value is the average).
        #[arg(short = 'r', long, default_value_t = 3)]
        reps: usize,
        /// GPU layers (matches llama-bench -ngl): >0 = Vulkan GPU forward; 0 = run on the CPU
        /// reference backend (no GPU), so `infr bench -ngl 0` is directly comparable to llama.cpp CPU.
        #[arg(long = "n-gpu-layers", visible_alias = "ngl", default_value_t = 999)]
        ngl: usize,
        /// Emit `[{"avg_ts": X}]` (same shape as `llama-bench -o json`) for scripted comparison.
        #[arg(long)]
        json: bool,
        /// What the run feeds the model. `llama-bench` (the default): random ids for the prefill,
        /// the depth fill and every decode step, as `llama-bench` feeds, so a figure compares with
        /// its figure. `text`: the built-in text (a frozen sample of infr's own docs and code) for
        /// the prefill and the depth fill, and the model's own greedy tokens for the decode, as a
        /// real session feeds; `text:FILE` does the same from FILE. A text shorter than the run
        /// needs is refused, never repeated. Every result line names its workload.
        #[arg(long, value_name = "WORKLOAD")]
        workload: Option<String>,
        /// Shared device/config flags: `--dev` (Vulkan/metal/cpu), `-u`/`--ubatch`, `-t`/`--threads`
        /// (`--ctx` is accepted too; it just sets INFR_CTX).
        #[command(flatten)]
        device: DeviceOpts,
    },
    /// Compare infr vs llama.cpp on coding-agent-shaped workloads (long context, replies at depth,
    /// whole turns). Shells out to `infr bench` and `llama-bench` with matching flags, same model+GPU.
    Compare {
        /// Model(s): one for the deep coding-agent scenarios, several with --sweep.
        #[arg(num_args = 1.., required = true)]
        models: Vec<String>,
        /// Survey mode: for EVERY model given, measure pp512 / tg128 / tg@depth on both tools and
        /// print a gap matrix + the worst ratios — the recurring "where are we behind llama.cpp"
        /// sweep. Without it, the single model gets the deep coding-agent scenarios below.
        #[arg(long)]
        sweep: bool,
        /// Decode depth for the sweep's at-depth metric.
        #[arg(long, default_value_t = 4096)]
        sweep_depth: usize,
        /// GPU device for both tools (matches llama-bench --dev; override if device order differs).
        #[arg(long, default_value = "Vulkan0")]
        dev: String,
        /// GPU layers for both tools (matches llama-bench -ngl): >0 = GPU; 0 = CPU comparison
        /// (infr CPU reference backend vs llama.cpp CPU). 0 lets `infr compare -ngl 0` bench CPU directly.
        #[arg(long = "n-gpu-layers", visible_alias = "ngl", default_value_t = 999)]
        ngl: usize,
        /// CPU threads for the -ngl 0 path on both tools (matches llama-bench -t). 0 = all cores.
        #[arg(short = 't', long, default_value_t = 0)]
        threads: usize,
        /// Repetitions per measurement (reported value is the average).
        #[arg(short = 'r', long, default_value_t = 3)]
        reps: usize,
        /// Pin the ubatch (per-forward chunk) on both tools. 0 = each tool's own default.
        #[arg(short = 'u', long = "ubatch-size", default_value_t = 0)]
        ubatch: usize,
        /// Session depths / prefill sizes (coding-agent scale). Stay within the model's context.
        #[arg(long, value_delimiter = ',', default_values_t = [8000usize, 16000, 32000])]
        ctx: Vec<usize>,
        /// Reply length for the decode-at-depth scenario.
        #[arg(long, default_value_t = 256)]
        gen: usize,
        /// Session turns as `P,G` (ingest P tokens, generate G). Repeat the flag for several shapes.
        #[arg(long = "turn", default_values_t = ["2048,256".to_string(), "8192,512".to_string()])]
        turns: Vec<String>,
        /// Path to the llama-bench binary.
        #[arg(long, default_value = "llama-bench")]
        llama_bench: String,
    },
}

// ---------------------------------------------------------------------------
// Signals — the graceful GPU shutdown path (see `infr_core::shutdown`)
// ---------------------------------------------------------------------------

/// Install the `SIGINT`/`SIGTERM` handlers, once, before anything touches the GPU.
///
/// The latch is [`infr_core::shutdown::request_shutdown`]: the first signal does nothing but a
/// lock-free compare-exchange, and the engine's poll sites see it at their next submit boundary,
/// drain the GPU work already in flight, unwind, and let the backend's `Drop` destroy the device.
/// A second signal is the user saying they have given up waiting, and `infr-plat` honours it
/// immediately. Passing the latch in is what keeps `infr-plat` a leaf crate — see its docs for the
/// async-signal-safety contract this function is relying on.
///
/// Chosen over `tokio::signal` (which is in the tree via tokio's `full` feature) because three of
/// the four subcommands — `run`, `bench`, `compare` — are plain synchronous code with no runtime to
/// hang a signal future off, and `serve` builds its runtime only after the model is loaded (uploads
/// = submits: a signal during LOAD must already be safe).
fn install_signal_handlers() {
    if let Err(e) = infr_plat::signal::install_handlers(infr_core::shutdown::request_shutdown) {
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
    use std::io::Write;
    let Some(signo) = infr_core::shutdown::shutdown_signal() else {
        return;
    };
    // Partial output the user already saw is theirs to keep — flush it.
    std::io::stdout().flush().ok();
    // print-ok: the CLI's own exit notice, deliberately ordered against the explicit stdout/stderr
    // flushes on either side of it.
    eprintln!("\ninfr: interrupted — GPU work drained, device released.");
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
    let Err(e) = run() else {
        return std::process::ExitCode::SUCCESS;
    };
    use std::io::Write;
    std::io::stdout().flush().ok();
    if e.is::<tune_check::OutOfTolerance>() {
        // print-ok: the CLI's own exit notice, after the report it refers to is flushed.
        eprintln!("infr: {e}");
    } else {
        // print-ok: the CLI's error report, in the form a `main` returning the error prints.
        eprintln!("Error: {e:?}");
    }
    std::process::ExitCode::from(exit_status(&e))
}

fn run() -> anyhow::Result<()> {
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
        .with_writer(std::io::stderr)
        .with_env_filter(
            tracing_subscriber::EnvFilter::try_from_default_env().unwrap_or_else(|_| "info".into()),
        )
        .init();
    install_signal_handlers();

    let cli = Cli::parse();

    // Packaging helpers (hidden): emit completions / man page and exit. The man page includes
    // every subcommand and flag straight from the clap definitions, so it can't drift.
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

    let Some(cmd) = cli.cmd else {
        // arg_required_else_help covers the bare invocation; a flag-only call lands here.
        use clap::CommandFactory;
        Cli::command().print_help()?;
        return Ok(());
    };

    // THE configuration, resolved exactly once: defaults < config file < `INFR_*` < flags/`--set`.
    // It is a VALUE, threaded into the commands as an `Arc` — there is deliberately no global
    // (R4).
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
            device, sampling, ..
        }
        | Cmd::Serve {
            device, sampling, ..
        } => {
            device.overrides(&mut layer)?;
            sampling.overrides(&mut layer);
        }
        Cmd::Bench { device, .. } => {
            device.overrides(&mut layer)?;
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
        Cmd::Pull { .. } | Cmd::Devices | Cmd::Compare { .. } => {}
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
            model,
            addr,
            parallel,
            ..
        } => cmd_serve(&model, &addr, parallel, cfg, specified),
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
            ..
        } => cmd_bench(
            &model, n_prompt, n_gen, depth, pg, reps, ngl, json, workload, cfg,
        ),
        Cmd::Compare {
            models,
            sweep,
            sweep_depth,
            dev,
            ngl,
            threads,
            reps,
            ubatch,
            ctx,
            gen,
            turns,
            llama_bench,
        } => {
            if sweep {
                cmd_compare_sweep(
                    &models,
                    sweep_depth,
                    &dev,
                    ngl,
                    threads,
                    reps,
                    ubatch,
                    &llama_bench,
                    cfg,
                    &global_flag_args(overrides),
                )
            } else {
                if models.len() > 1 {
                    anyhow::bail!(
                        "compare without --sweep takes ONE model (got {}); pass --sweep for the \
                         multi-model survey",
                        models.len()
                    );
                }
                cmd_compare(
                    &models[0],
                    &dev,
                    ngl,
                    threads,
                    reps,
                    ubatch,
                    &ctx,
                    gen,
                    &turns,
                    &llama_bench,
                    cfg,
                    &global_flag_args(overrides),
                )
            }
        }
    }
}

/// The global `--config` / `--set` flags this invocation was given, spelled for a child `infr`.
///
/// `infr compare` measures infr by running `infr bench` as a child process, which resolves its own
/// configuration: without these it would be measured under defaults while the diffusion arm, run
/// in-process, used the full configuration — rows of one comparison under different settings. The
/// environment (`INFR_*`) and the discovered config file are inherited already; only the flags are
/// not.
fn global_flag_args(overrides: &ConfigOverrides) -> Vec<std::ffi::OsString> {
    let mut args = Vec::new();
    if let Some(path) = &overrides.config_path {
        args.push("--config".into());
        args.push(path.clone().into_os_string());
    }
    for set in &overrides.sets {
        args.push("--set".into());
        args.push(set.into());
    }
    args
}

use anyhow::{anyhow, Context};
use std::path::{Path, PathBuf};

/// Which paths some LAYER actually specified — the question a resolved [`Config`] cannot answer,
/// because it is all values and no provenance (`sampling.temp == 0.0` cannot tell `--temp 0` from
/// "nobody said anything", and the difference decides whether the model's recommended sampling
/// applies).
///
/// Re-derives the three layers through their PURE halves (re-reading the config file, which is why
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
    use infr_core::config::{cli as cfg_cli, file as cfg_file, ConfigLayer};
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

/// `-t`/`--threads` → `RAYON_NUM_THREADS`.
///
/// PERMANENT, unlike the bridge below: rayon's global pool has no input other than the process
/// environment, and `device.threads` is not an `INFR_*` knob — it only ever
/// comes from the flag or the config file, so publishing it is the whole delivery mechanism, not a
/// stand-in for one. Must run before any parallel work spins the pool up, hence: in `main`.
fn publish_thread_count(cfg: &Config) {
    if let Some(t) = cfg.device.threads.or_else(default_thread_count) {
        // TODO(edition-2024): `std::env::set_var` becomes an `unsafe fn` in edition 2024, so THIS
        // call is the migration point for this crate — bumping the edition will not compile until
        // it is wrapped in `unsafe { .. }` with the argument below written out as its SAFETY note.
        // Why it is sound today, and will still be sound then: `set_var` is only UB when it races
        // another thread reading or writing the environment (glibc's `setenv` can reallocate
        // `environ` out from under a concurrent `getenv`). This runs from `main`, in the
        // single-threaded prologue, BEFORE rayon's global pool is built, before any backend
        // spawns a worker, and before any tokio runtime exists — the same placement requirement
        // the doc comment above already imposes for the value to be picked up at all. Do not move
        // this call later to satisfy anything else; the correctness argument and the
        // does-it-work-at-all argument are the same argument.
        std::env::set_var("RAYON_NUM_THREADS", t.to_string());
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
    infr_prof_rt::set_profile_out(cfg.prof.out.as_deref().and_then(|p| p.to_str()));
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
/// children report for themselves, into the same `prof.out`, which an armed parent would print a
/// false empty report after and overwrite. Its one in-process run, a diffusion-gemma model's,
/// arms the report itself ([`ModelBench::dg_infr`]). That keeps the parent out of `prof.out` for
/// every `compare` but a `--sweep` mixing a diffusion-gemma model with others: there the parent
/// is armed and its exit report still overwrites the last child's file (backlog B-PROF-SWEEP-OUT).
fn runs_a_model(cmd: &Cmd) -> bool {
    match cmd {
        Cmd::Run { .. } | Cmd::Serve { .. } | Cmd::Multi { .. } | Cmd::Bench { .. } => true,
        Cmd::Tune { action } => match action {
            TuneCmd::Check { .. } => true,
            TuneCmd::Show { .. } | TuneCmd::List { .. } | TuneCmd::Audit => false,
        },
        Cmd::Pull { .. } | Cmd::Devices | Cmd::Compare { .. } => false,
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
            Ok(r) => infr_hub::ensure(&r, cfg).map_err(|e| anyhow!("{e}"))?,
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

/// `infr devices` — enumerate the Vulkan physical devices (index/name/type/VRAM), mark the default
/// pick, and report external-memory extensions so the multi-GPU campaign can see the P2P surface,
/// and each device's last-level cache figure as far as it is known without opening the device.
fn cmd_devices(cfg: &Config) -> anyhow::Result<()> {
    let devs = infr_vulkan::VulkanBackend::enumerate_devices(cfg).map_err(|e| anyhow!("{e}"))?;
    if devs.is_empty() {
        // print-ok: program OUTPUT — the `infr devices` / `infr resolve` listing users pipe.
        println!("no Vulkan GPU found (CPU devices such as llvmpipe are not listed)");
        return Ok(());
    }
    // print-ok: program OUTPUT — the `infr devices` / `infr resolve` listing users pipe.
    println!(
        "{} Vulkan device(s) (select with `--dev VulkanN` / `INFR_DEV=VulkanN`):\n",
        devs.len()
    );
    for d in &devs {
        let mark = if d.is_default_pick {
            "  <- default"
        } else {
            ""
        };
        // Bytes → GiB with one decimal (matches the backend's fmt_bytes feel; local to avoid a dep).
        let vram = format!("{:.1} GiB", d.vram_bytes as f64 / (1u64 << 30) as f64);
        // print-ok: program OUTPUT — the `infr devices` / `infr resolve` listing users pipe.
        println!(
            "  Vulkan{}: {} [{}, {} device-local]{}",
            d.index, d.name, d.device_type, vram, mark
        );
        if let Some((cap, real)) = d.vram_limit {
            let gib = |b: u64| b as f64 / (1u64 << 30) as f64;
            // print-ok: program OUTPUT — the `infr devices` / `infr resolve` listing users pipe.
            println!(
                "           vram limit: a run budgets against {:.1} GiB, not this device's \
                 {:.1} GiB (INFR_VRAM_LIMIT / kernels.vulkan.vram_limit)",
                gib(cap),
                gib(real)
            );
        }
        let mut ext = Vec::new();
        if d.external_memory {
            ext.push("external_memory");
        }
        if d.external_memory_fd {
            ext.push("external_memory_fd");
        }
        if d.external_memory_dma_buf {
            ext.push("external_memory_dma_buf");
        }
        // print-ok: program OUTPUT — the `infr devices` / `infr resolve` listing users pipe.
        println!(
            "           external-memory: {}",
            if ext.is_empty() {
                "none".to_string()
            } else {
                ext.join(", ")
            }
        );
        // print-ok: program OUTPUT — the `infr devices` / `infr resolve` listing users pipe.
        println!("           last-level cache: {}", llc_line(&d.llc));
    }
    Ok(())
}

/// `infr devices`' last-level cache line: the figure and where it came from.
fn llc_line(f: &infr_vulkan::LlcFigure) -> String {
    match f.bytes {
        None => f.source.clone(),
        Some(0) => format!("not known ({})", f.source),
        Some(b) => format!(
            "{:.1} MiB, {b} bytes ({})",
            b as f64 / (1u64 << 20) as f64,
            f.source
        ),
    }
}

/// `infr tune`: `show` and `list` print the tuning parameter set of one Vulkan device, resolved
/// exactly as a run on it would resolve it (the same config, environment and command line), by
/// creating the backend; `check` is [`tune_check::run`]; `audit` runs the offline built-in
/// tuning-table audit (`infr_vulkan::tuning::audit_builtin_table`).
fn cmd_tune(action: &TuneCmd, cfg: &Arc<Config>) -> anyhow::Result<()> {
    match action {
        TuneCmd::Show { json, .. } => {
            let be = tune_backend(cfg)?;
            // Settles `device.llc_bytes`, measuring it if nothing gives it yet: this is where a
            // user looks for the figure.
            let report = &be.tuning_report_measured();
            let vram = be.vram();
            if *json {
                // print-ok: program OUTPUT — the `infr tune show --json` document.
                println!(
                    "{}",
                    serde_json::to_string_pretty(&tune_json(report, &vram))?
                );
            } else {
                // print-ok: program OUTPUT — the `infr tune show` listing users pipe and paste.
                print!("{}", format_tune_show(report, &vram));
            }
            Ok(())
        }
        TuneCmd::List { family, .. } => {
            let be = tune_backend(cfg)?;
            let report = be.tuning_report();
            if let Some(f) = family.as_deref() {
                let known = report
                    .params
                    .iter()
                    .any(|p| p.key.split('.').next() == Some(f));
                if !known {
                    let mut families: Vec<&str> = report
                        .params
                        .iter()
                        .filter_map(|p| p.key.split('.').next())
                        .collect();
                    families.dedup();
                    anyhow::bail!("no tuning family `{f}` (families: {})", families.join(", "));
                }
            }
            // print-ok: program OUTPUT — the `infr tune list` listing.
            print!("{}", report.list(family.as_deref()));
            Ok(())
        }
        TuneCmd::Check {
            model,
            against: Against::CpuReference,
            json,
            ..
        } => tune_check::run(model, *json, cfg),
        TuneCmd::Audit => {
            let audit = infr_vulkan::tuning::audit_builtin_table();
            // print-ok: program OUTPUT — the `infr tune audit` report.
            print!("{}", audit.format());
            Ok(())
        }
    }
}

/// Require `cfg` to select a Vulkan device (the default, or an explicit `VulkanN`), refusing
/// `cpu`, `metal`, or an invalid `device.dev` (`--dev` / `INFR_DEV` / `[device] dev`) before
/// opening a Vulkan backend.
pub(crate) fn ensure_vulkan_backend(cfg: &Config) -> anyhow::Result<()> {
    match selected_backend(cfg)? {
        Backend::Vulkan(_) => Ok(()),
        Backend::Cpu => anyhow::bail!(
            "`infr tune` tunes Vulkan devices, and the selected device is `cpu` \
             (`--dev` / INFR_DEV / `[device] dev`)"
        ),
        Backend::Metal => anyhow::bail!(
            "`infr tune` tunes Vulkan devices, and the selected device is `metal` \
             (`--dev` / INFR_DEV / `[device] dev`)"
        ),
    }
}

/// The Vulkan backend `infr tune` reads a device's tuning from: the one a run under `cfg` would
/// create.
fn tune_backend(cfg: &Arc<Config>) -> anyhow::Result<infr_vulkan::VulkanBackend> {
    ensure_vulkan_backend(cfg)?;
    infr_vulkan::VulkanBackend::new_with(Arc::clone(cfg)).map_err(|e| anyhow!("{e}"))
}

/// Human-readable byte size for `infr tune show`'s memory line (matches `infr-vulkan`'s
/// `fmt_bytes`).
fn fmt_mem_bytes(b: u64) -> String {
    const KIB: u64 = 1 << 10;
    const MIB: u64 = 1 << 20;
    const GIB: u64 = 1 << 30;
    match b {
        b if b >= GIB => format!("{:.2} GiB", b as f64 / GIB as f64),
        b if b >= MIB => format!("{:.1} MiB", b as f64 / MIB as f64),
        b if b >= KIB => format!("{:.1} KiB", b as f64 / KIB as f64),
        b => format!("{b} B"),
    }
}

/// The `memory:` header line of `infr tune show`, aligned to the 9-column header (`device:  `,
/// `memory:  `, `match:   `, `hash:    `, `rows:`).
fn format_tune_memory(vram: &infr_vulkan::VramInfo) -> String {
    let mut tags: Vec<&'static str> = Vec::new();
    if !vram.live {
        tags.push("static");
    }
    if vram.uma {
        tags.push("unified");
    }
    let limit_clause = vram.configured_limit.map(|lim| {
        let real = vram.device_total();
        if vram.limited_from.is_some() {
            format!(
                "limit {}, capping {} device",
                fmt_mem_bytes(lim),
                fmt_mem_bytes(real)
            )
        } else {
            format!(
                "limit {} >= {} device, no effect",
                fmt_mem_bytes(lim),
                fmt_mem_bytes(real)
            )
        }
    });
    let detail = match (tags.is_empty(), limit_clause) {
        (true, None) => String::new(),
        (false, None) => format!(" ({})", tags.join(", ")),
        (true, Some(lim)) => format!(" ({lim})"),
        (false, Some(lim)) => format!(" ({}; {lim})", tags.join(", ")),
    };
    format!(
        "memory:  {} available / {} total{detail}",
        fmt_mem_bytes(vram.available),
        fmt_mem_bytes(vram.total)
    )
}

/// `infr tune show`'s text output: inserts the live `memory:` line right after `device:` so the
/// offline `TuningReport::show()` fixture snapshots stay untouched.
fn format_tune_show(
    report: &infr_vulkan::tuning::TuningReport,
    vram: &infr_vulkan::VramInfo,
) -> String {
    let shown = report.show();
    let mem_line = format_tune_memory(vram);
    match shown.split_once('\n') {
        Some((first, rest)) => format!("{first}\n{mem_line}\n{rest}"),
        None => format!("{shown}\n{mem_line}\n"),
    }
}

/// `infr tune show --json`'s document.
fn tune_json(
    r: &infr_vulkan::tuning::TuningReport,
    vram: &infr_vulkan::VramInfo,
) -> serde_json::Value {
    let d = &r.device;
    serde_json::json!({
        "device": {
            "name": d.name,
            "vendor": d.vendor(),
            "vendor_id": format!("{:#06x}", d.vendor_id),
            "device_id": format!("{:#06x}", d.device_id),
            "driver": d.driver,
            "driver_version": format!("{:#x}", d.driver_version),
            "arch": d.arch,
            "integrated": d.integrated,
            "compute_units": d.compute_units,
            "subgroup_min": d.subgroup_min,
            "subgroup_max": d.subgroup_max,
            "wave64": d.wave64,
            "max_shared_memory": d.max_shared_memory,
            "matrix_units": d.matrix_units,
            "dot_accelerated": d.dot_accelerated,
        },
        "memory": {
            "total_bytes": vram.total,
            "available_bytes": vram.available,
            "device_total_bytes": vram.device_total(),
            "limit_bytes": vram.configured_limit,
            "live": vram.live,
            "unified": vram.uma,
        },
        "match": r.match_key(),
        "hash": r.hash(),
        "rows_off": r.rows_off,
        "rows": r.rows.iter().map(|row| serde_json::json!({
            "id": row.id,
            "level": row.level,
            "verified": row.verified,
            "params": row.params,
        })).collect::<Vec<_>>(),
        "params": r.params.iter().map(|p| serde_json::json!({
            "key": p.key,
            "value": p.value,
            "source": p.source,
            "kind": p.kind,
            "range": p.range,
            "axis": p.axis,
        })).collect::<Vec<_>>(),
    })
}

fn cmd_pull(model: &str, cfg: &Config) -> anyhow::Result<()> {
    let r = infr_hub::ModelRef::parse(model).map_err(|e| anyhow!("{e}"))?;
    // `pull` checks HF for the repo's latest commit and updates a stale cache (run/serve stay
    // cache-first via `ensure`). Offline → falls back to the cached copy.
    let path = infr_hub::ensure_latest(&r, cfg).map_err(|e| anyhow!("{e}"))?;
    // print-ok: program OUTPUT — the `infr devices` / `infr resolve` listing users pipe.
    println!("{}", path.display());
    Ok(())
}

/// Streams generated text through THE shared reasoning splitter (`infr_engine::ChatStream` — the
/// same one `infr serve` emits OpenAI deltas from), dimming the reasoning so it's visually
/// distinct from the answer. Because run and serve consume one splitter, every thinking model is
/// exposed identically on both surfaces — a new reasoning format lands in `infr-chat` once. On a
/// non-TTY the raw model text passes through untouched (markers preserved for piped output).
struct ThinkRender {
    split: infr_engine::ChatStream,
    in_think: bool,
    tty: bool,
}
impl ThinkRender {
    /// `thinking` is whether thinking is on for the turn, as its prompt was rendered
    /// ([`infr_engine::thinking_enabled`]).
    fn new(thinking: bool) -> Self {
        use std::io::IsTerminal;
        Self {
            split: infr_engine::ChatStream::new(None, thinking),
            in_think: false,
            tty: std::io::stdout().is_terminal(),
        }
    }
    fn feed(&mut self, delta: &str) {
        use std::io::Write;
        if !self.tty {
            // print-ok: program OUTPUT — the token-streaming path, which writes stdout raw and takes no
            // lock (see `infr_plat::signal::install_handlers`); `tracing` allocates and locks.
            print!("{delta}");
            let _ = std::io::stdout().flush();
            return;
        }
        let in_think = &mut self.in_think;
        self.split.push(delta, &mut |d| Self::render(d, in_think));
        let _ = std::io::stdout().flush();
    }
    fn finish(&mut self) {
        use std::io::Write;
        if self.tty {
            let in_think = &mut self.in_think;
            self.split.finish(&mut |d| Self::render(d, in_think));
            if *in_think {
                // print-ok: program OUTPUT — the token-streaming path, which writes stdout raw and takes no
                // lock (see `infr_plat::signal::install_handlers`); `tracing` allocates and locks.
                print!("[0m");
                self.in_think = false;
            }
        }
        // print-ok: program OUTPUT — the token-streaming path, which writes stdout raw and takes no
        // lock (see `infr_plat::signal::install_handlers`); `tracing` allocates and locks.
        println!();
        let _ = std::io::stdout().flush();
    }
    /// Style transitions ride the delta KIND: entering Reasoning dims+italicizes, entering
    /// Content resets. The splitter already stripped the markers.
    fn render(d: infr_engine::Delta, in_think: &mut bool) {
        match d {
            infr_engine::Delta::Reasoning(t) => {
                if !*in_think {
                    // print-ok: program OUTPUT — the token-streaming path, which writes stdout raw and takes no
                    // lock (see `infr_plat::signal::install_handlers`); `tracing` allocates and locks.
                    print!("[2;3m");
                    *in_think = true;
                }
                // print-ok: program OUTPUT — the token-streaming path, which writes stdout raw and takes no
                // lock (see `infr_plat::signal::install_handlers`); `tracing` allocates and locks.
                print!("{t}");
            }
            infr_engine::Delta::Content(t) => {
                if *in_think {
                    // Close the dim reasoning with a blank line: `<think>` models emit their own
                    // whitespace around `</think>`, but channel-format models (diffusion-gemma,
                    // E2B) end reasoning at a bare `<channel|>` — without this the answer renders
                    // GLUED to the last thinking line ("…clearly.The capital of France is Paris.").
                    // print-ok: program OUTPUT — the token-streaming path, which writes stdout raw and takes no
                    // lock (see `infr_plat::signal::install_handlers`); `tracing` allocates and locks.
                    print!("[0m\n\n");
                    *in_think = false;
                    // The splitter strips markers, not whitespace: a think-model's own newline
                    // after `</think>` shouldn't stack a third blank line on top of ours.
                    // print-ok: program OUTPUT — the token-streaming path, which writes stdout raw and takes no
                    // lock (see `infr_plat::signal::install_handlers`); `tracing` allocates and locks.
                    print!("{}", t.trim_start_matches('\n'));
                    return;
                }
                // print-ok: program OUTPUT — the token-streaming path, which writes stdout raw and takes no
                // lock (see `infr_plat::signal::install_handlers`); `tracing` allocates and locks.
                print!("{t}");
            }
            infr_engine::Delta::ToolCall { .. } => {}
            infr_engine::Delta::Logprob(_) => {}
        }
    }
}

/// Build the per-backend generation primitive (`ChatModel`) for run AND serve, from the backend the
/// resolved config selects ([`selected_backend`]) and the cheap diffusion-gemma arch peek the caller
/// already did. ONE funnel so `cmd_run` and `cmd_serve` can never disagree on how a backend is
/// constructed (the DG→Metal→CPU→Vulkan selection used to be copy-pasted in both). The backend
/// banner goes to stderr on both surfaces.
fn build_chat_model(
    gguf: &Path,
    tok: Option<&Path>,
    is_dg: bool,
    cfg: &Arc<Config>,
) -> anyhow::Result<Box<dyn infr_llama::chat::ChatModel + Send>> {
    let backend = selected_backend(cfg)?;
    if is_dg {
        // diffusion-gemma (Phase 3/D, docs/models/diffusion-gemma.md): the entropy-bound block-diffusion
        // loop over a persistent session — Vulkan by default, CPU under INFR_DEV=cpu, Metal under
        // INFR_DEV=metal (the non-macOS build still compiles the Metal arm; `DiffusionGemmaChat::generate`
        // errors clearly at runtime there).
        tracing::info!(
            "[{} — diffusion-gemma entropy-bound block decode]",
            match backend {
                Backend::Cpu => "cpu backend",
                Backend::Metal => "metal backend",
                Backend::Vulkan(_) => "vulkan seam",
            }
        );
        let loaded = infr_llama::SeamModel::load_with(gguf, tok, cfg.clone())?;
        return Ok(match backend {
            Backend::Cpu => Box::new(infr_llama::chat::DiffusionGemmaChat::new_cpu(loaded)),
            Backend::Metal => Box::new(infr_llama::chat::DiffusionGemmaChat::new_metal(loaded)),
            Backend::Vulkan(_) => Box::new(infr_llama::chat::DiffusionGemmaChat::new(loaded)),
        });
    }
    match &backend {
        Backend::Metal => {
            tracing::info!(
                "[metal backend — dense/MoE forward on Apple GPU via the agnostic compute graph, persistent KV session]"
            );
            #[cfg(target_os = "macos")]
            {
                metal_chat_model(gguf, tok, cfg)
            }
            #[cfg(not(target_os = "macos"))]
            {
                Ok(Box::new(infr_llama::chat::CpuDenseChat::new_metal(
                    infr_llama::SeamModel::load_with(gguf, tok, cfg.clone())?,
                )))
            }
        }
        Backend::Cpu => {
            tracing::info!(
                "[cpu backend — dense/MoE forward on CPU via the agnostic compute graph, no GPU]"
            );
            Ok(Box::new(infr_llama::chat::CpuDenseChat::new(
                infr_llama::SeamModel::load_with(gguf, tok, cfg.clone())?,
            )))
        }
        // The default: dense/MoE on the VULKAN agnostic seam — persistent multi-slot KV sessions
        // (per-turn suffix-only prefill), record-once decode replay, MoE expert auto-fit. qwen35
        // (Qwen3.5) lands here too (same seam, `Config::from_gguf` + `MixerW::DeltaNet`), as does
        // llama4 Scout (its Q2_K bank runs on the paged expert cache).
        Backend::Vulkan(_) => {
            tracing::info!(
                "[vulkan seam — dense/MoE on the agnostic compute graph, persistent KV session]"
            );
            Ok(Box::new(infr_llama::chat::DenseSeamChat::new(
                infr_llama::SeamModel::load_with(gguf, tok, cfg.clone())?,
            )))
        }
    }
}

fn cmd_run(
    model: &str,
    message: Option<&str>,
    diffusion_visual: &str,
    cfg: &Arc<Config>,
    specified: &PartialConfig,
) -> anyhow::Result<()> {
    use std::io::Write;
    let (gguf, tok) = resolve(model, cfg)?;
    // Stamped next to the mapping it guards, then checked before every turn below.
    let watch = infr_llama::WeightWatch::open_model(&gguf)?;
    // diffusion-gemma (block text-diffusion, Phase 3 — docs/models/diffusion-gemma.md): a cheap arch peek
    // (no full SeamModel load) so the default token budget below and the ChatModel selection further
    // down can both branch on it. -n/max_new drives `blocks = ceil(n_predict / canvas_length)`
    // (256-token canvas) rather than autoregressive tokens, so the AR default of 2048 would run 8
    // whole blocks for a "Hi" reply; 1024 (4 blocks) is the same order of magnitude as a normal
    // chat reply and still overridable via INFR_MAX_NEW.
    let is_dg = infr_llama::diffusion::is_diffusion_gemma(&gguf);
    // Generation ceiling per reply (a turn also caps to remaining context). High enough for long
    // answers (lists/stories); override with `--max-new` / `sampling.max_new` / INFR_MAX_NEW.
    //
    // The knob has TWO defaults on this path — 2048 autoregressive, 1024 for diffusion-gemma — and
    // `SamplingCfg::default()` can only carry one, so the fallback stays HERE (R5) and `specified`
    // decides which side to take. That is exactly what the transitional env bridge used to encode
    // by publishing `INFR_MAX_NEW` only when a layer had named it.
    let max_new = if specified.is_path_set("sampling.max_new") {
        cfg.sampling.max_new
    } else if is_dg {
        1024
    } else {
        2048
    };

    // Multi-GPU PIPELINE (layer-split): `INFR_PIPELINE=Vulkan0,Vulkan1` splits ONE model's layers
    // across the listed devices (weights + KV per-layer resident on their device, the residual
    // handed across the boundary). One-shot (a single message), dense models only — a capacity
    // path (run a model too big for one device), byte-identical to single-device. Unset ⇒ the
    // normal persistent-session chat below (byte-for-byte unchanged).
    if let Some(devices) = infr_llama::seam::pipeline_devices(cfg).map(<[usize]>::to_vec) {
        let Some(msg) = message else {
            anyhow::bail!(
                "INFR_PIPELINE runs one-shot: pass a message, e.g. \
                 INFR_PIPELINE=Vulkan0,Vulkan1 infr run {model} \"your prompt\""
            );
        };
        if is_dg || !matches!(selected_backend(cfg)?, Backend::Vulkan(_)) {
            anyhow::bail!("INFR_PIPELINE is a Vulkan dense path — not compatible with INFR_DEV=cpu / INFR_DEV=metal / diffusion-gemma");
        }
        let cfg = apply_model_sampling_defaults(cfg, specified, &gguf);
        let loaded = infr_llama::SeamModel::load_with(&gguf, tok.as_deref(), cfg)?;
        let rendered = loaded.render_chat(msg)?;
        let out = loaded.generate_dense_vulkan_pipeline(&devices, &rendered, max_new)?;
        // print-ok: program OUTPUT — the one-shot generated text, the point of the command.
        println!("{out}");
        return Ok(());
    }

    // Multi-GPU TENSOR PARALLELISM: `INFR_TENSOR_PARALLEL=Vulkan0,Vulkan1` SHARDS each layer's weight
    // matrices across the listed devices (column-parallel q/k/v/gate/up, row-parallel o/down) with a
    // P2P all-reduce per attention + per FFN — the single-stream decode speedup (splits the weight
    // GEMV). One-shot, dense models only; output equals single-device to reduction-order tolerance.
    // Unset ⇒ the normal persistent-session chat below (byte-for-byte unchanged).
    if let Some(devices) = infr_llama::seam::tensor_parallel_devices(cfg).map(<[usize]>::to_vec) {
        let Some(msg) = message else {
            anyhow::bail!(
                "INFR_TENSOR_PARALLEL runs one-shot: pass a message, e.g. \
                 INFR_TENSOR_PARALLEL=Vulkan0,Vulkan1 infr run {model} \"your prompt\""
            );
        };
        if is_dg || !matches!(selected_backend(cfg)?, Backend::Vulkan(_)) {
            anyhow::bail!("INFR_TENSOR_PARALLEL is a Vulkan dense path — not compatible with INFR_DEV=cpu / INFR_DEV=metal / diffusion-gemma");
        }
        let cfg = apply_model_sampling_defaults(cfg, specified, &gguf);
        let loaded = infr_llama::SeamModel::load_with(&gguf, tok.as_deref(), cfg)?;
        let rendered = loaded.render_chat(msg)?;
        let out = loaded.generate_dense_vulkan_tp(&devices, &rendered, max_new)?;
        // print-ok: program OUTPUT — the one-shot generated text, the point of the command.
        println!("{out}");
        return Ok(());
    }

    // Multi-GPU EXPERT PARALLELISM (MoE): `INFR_EXPERT_PARALLEL=Vulkan0,Vulkan1` SPLITS the model's
    // experts across the listed devices (rank r owns experts [r·E/W, (r+1)·E/W)); the router +
    // attention run replicated on every rank, each computes only its band's experts, and one P2P
    // all-reduce per MoE layer combines the partial expert outputs — a capacity split + parallel
    // expert compute. One-shot, MoE models only; output equals single-device to reduction-order
    // tolerance. Unset ⇒ the normal persistent-session chat below (byte-for-byte unchanged).
    if let Some(devices) = infr_llama::seam::expert_parallel_devices(cfg).map(<[usize]>::to_vec) {
        let Some(msg) = message else {
            anyhow::bail!(
                "INFR_EXPERT_PARALLEL runs one-shot: pass a message, e.g. \
                 INFR_EXPERT_PARALLEL=Vulkan0,Vulkan1 infr run {model} \"your prompt\""
            );
        };
        if is_dg || !matches!(selected_backend(cfg)?, Backend::Vulkan(_)) {
            anyhow::bail!("INFR_EXPERT_PARALLEL is a Vulkan MoE path — not compatible with INFR_DEV=cpu / INFR_DEV=metal / diffusion-gemma");
        }
        let cfg = apply_model_sampling_defaults(cfg, specified, &gguf);
        let loaded = infr_llama::SeamModel::load_with(&gguf, tok.as_deref(), cfg)?;
        let rendered = loaded.render_chat(msg)?;
        let out = loaded.generate_moe_vulkan_ep(&devices, &rendered, max_new)?;
        // print-ok: program OUTPUT — the one-shot generated text, the point of the command.
        println!("{out}");
        return Ok(());
    }

    // Build the per-backend generation primitive (`ChatModel`) — the ONE `build_chat_model` funnel
    // shared with `cmd_serve` (DG→Metal→CPU→Vulkan by the env-selected backend) — then wrap it in
    // the ONE shared `Chat` (infr_llama::model) that owns history + `<think>`-stripping and drives
    // the single REPL below. Every backend does history-based multi-turn; qwen35 (Qwen3.5) rides
    // the SAME standard `ChatModel` structs (issue #30). Model-aware chat sampling first (arch-family
    // table, generation_config sibling, then the GGUF's `general.sampling.*` keys; a user
    // `--temp`/`--top-k`/`--top-p` already in the env wins).
    let cfg = apply_model_sampling_defaults(cfg, specified, &gguf);
    let mut model = build_chat_model(&gguf, tok.as_deref(), is_dg, &cfg)?;
    // Compile the lazily-built pipelines NOW (like `serve` does before its first request) so the
    // first turn's reported prefill rate measures prefill, not one-time pipeline builds — a cold
    // diffusion-gemma prefill measured 26 t/s vs 1424 t/s warm, all compile.
    model.warmup()?;
    let mut chat = infr_llama::chat::Chat::new(model, infr_engine::thinking_enabled(&cfg));
    // Live denoise canvas view (diffusion-gemma only — see `DiffusionVisual`'s doc); `None` when
    // unset/not-DG/not-a-tty leaves `run_chat_turn` on the exact pre-existing `chat.turn` path.
    let mut visual = if is_dg {
        DiffusionVisual::new(&gguf, diffusion_visual, &cfg)?
    } else {
        None
    };

    // One-shot (a message) or an interactive multi-turn REPL (every backend now supports it).
    if let Some(m) = message {
        run_chat_turn(
            &mut chat,
            m,
            max_new,
            visual.as_mut(),
            &watch,
            infr_engine::thinking_enabled(&cfg),
        )?;
        return Ok(());
    }
    loop {
        match chat.repl_status() {
            // print-ok: program OUTPUT — the token-streaming path, which writes stdout raw and takes no
            // lock (see `infr_plat::signal::install_handlers`); `tracing` allocates and locks.
            Some(s) => print!("\n[{s}] > "),
            // print-ok: program OUTPUT — the token-streaming path, which writes stdout raw and takes no
            // lock (see `infr_plat::signal::install_handlers`); `tracing` allocates and locks.
            None => print!("\n> "),
        }
        std::io::stdout().flush().ok();
        let mut line = String::new();
        if read_line_interruptible(&mut line)? == 0 {
            break; // EOF, or a signal arrived while we sat at the prompt
        }
        let line = line.trim();
        if line.is_empty() {
            continue;
        }
        if matches!(line, "exit" | "quit" | ":q" | ":quit") {
            break;
        }
        if let Err(e) = run_chat_turn(
            &mut chat,
            line,
            max_new,
            visual.as_mut(),
            &watch,
            infr_engine::thinking_enabled(&cfg),
        ) {
            // A shutdown-aborted turn reports the abort as an error; don't print it as a failure,
            // just leave the REPL (main then exits 130/143).
            if !infr_core::shutdown::shutdown_requested() {
                // print-ok: the REPL's reply to a failed turn, not a diagnostic about the process — kept
                // unprefixed so it reads like a shell reporting a failed command.
                eprintln!("error: {e}");
            }
        }
        if infr_core::shutdown::shutdown_requested() {
            break;
        }
    }
    Ok(())
}

/// `read_line` that gives up when a signal has latched the shutdown.
///
/// `Stdin::read_line` cannot: `BufRead::read_until` swallows `EINTR` and re-issues the `read`, so a
/// Ctrl-C at an IDLE chat prompt would leave the latch set but the process parked on the terminal
/// until the user pressed Enter. Reading fd 0 directly lets the `EINTR` (the handler installs
/// without `SA_RESTART`) come back to us, where we check the latch and return EOF. On a Windows
/// console the seam does the same with `ReadConsoleW`'s aborted read (see
/// [`infr_plat::stdin::read_byte`]).
///
/// Byte-at-a-time so no input past the newline is ever consumed (nothing else in the process reads
/// stdin, but over-reading a pipe would silently eat the next prompt). One syscall per typed
/// character is free at human speed.
///
/// Returns bytes read (0 = EOF or shutdown), like `read_line`.
fn read_line_interruptible(line: &mut String) -> anyhow::Result<usize> {
    let mut buf: Vec<u8> = Vec::new();
    loop {
        if infr_core::shutdown::shutdown_requested() {
            return Ok(0);
        }
        match infr_plat::stdin::read_byte() {
            Ok(None) => break, // EOF
            Ok(Some(b)) => {
                buf.push(b);
                if b == b'\n' {
                    break;
                }
            }
            // A signal arrived: the latch check at the top of the loop decides what to do about
            // it. Unix and a Windows console produce this; redirected input cannot — see the seam's
            // docs.
            Err(e) if e.kind() == std::io::ErrorKind::Interrupted => continue,
            Err(e) => return Err(e.into()),
        }
    }
    line.push_str(&String::from_utf8_lossy(&buf));
    Ok(buf.len())
}

/// Run one chat turn through the shared [`infr_llama::chat::Chat`]: stream pieces via the `<think>` renderer, then
/// print the prefill/decode stats line. `visual: Some` (diffusion-gemma, `INFR_DIFFUSION_VISUAL`
/// set, stdout a tty) drives the turn through `turn_with_step_hook` instead, so the live canvas
/// view redraws in a reserved terminal region while a block denoises; `None` is the exact
/// pre-existing `chat.turn` call, byte-for-byte.
///
/// `on_piece` now fires once PER FINISHED BLOCK (`DiffusionGemmaChat::generate_impl` streams each
/// block's committed text through the shared detok as soon as `diffusion_generate`'s `on_block`
/// hands it over — see that fn's doc), not once for the whole reply at turn end. So each call
/// erases whatever live region is currently reserved (`DiffusionVisual::end`, a no-op if none is —
/// e.g. before the very first block), which lets the just-finished block's text print normally
/// and PERMANENTLY via `render.feed` right where the region's cursor was left, scrolling up
/// naturally like any other transcript text. `DiffusionVisual::step` then lazily reserves a FRESH
/// region below that printed text the next time a block starts denoising — so the live-updating
/// region only ever shows the CURRENT in-progress block, never a finished one.
fn run_chat_turn(
    chat: &mut infr_llama::chat::Chat,
    message: &str,
    max_new: usize,
    visual: Option<&mut DiffusionVisual>,
    watch: &infr_llama::WeightWatch,
    thinking: bool,
) -> anyhow::Result<()> {
    // Checked at BOTH ends of the turn, and the two catch different things. Before: a REPL session
    // outlives any number of things happening to the model file, so turn five must not be answered
    // out of a mapping that stopped matching after turn two. After: one turn can generate for
    // minutes, and a change landing inside that window would otherwise go unmentioned until the
    // next turn — or, for a one-shot `infr run`, never.
    watch.check()?;
    let mut render = ThinkRender::new(thinking);
    let stats = match visual {
        Some(v) => {
            // Both closures below only need transient access (never concurrently — generation is
            // single-threaded and `on_step`/`on_piece` never interleave), so a `RefCell` lets them
            // share `v` without two simultaneous `&mut` captures.
            let visual = std::cell::RefCell::new(v);
            // Buffer the streamed pieces instead of feeding ThinkRender per block: the
            // template-aware rendering (think/channel-marker handling) only formats correctly
            // over the COMPLETE response — per-block feeding split markers across pieces and
            // broke the formatting (user report). The live region is the in-progress display;
            // the one-shot render below is the permanent transcript.
            let buffered = std::cell::RefCell::new(String::new());
            let mut on_piece = |p: &str| {
                buffered.borrow_mut().push_str(p);
            };
            let mut on_step =
                |view: infr_llama::diffusion::StepView| visual.borrow_mut().step(view);
            let result =
                chat.turn_with_step_hook(message, max_new, &mut on_piece, Some(&mut on_step));
            // Erase the live region first, then render the whole response through the
            // template-aware renderer exactly once — correct formatting, no duplication.
            visual.borrow_mut().end();
            render.feed(&buffered.borrow());
            result?
        }
        None => chat.turn(message, max_new, &mut |p| render.feed(p))?,
    };
    render.finish();
    // The reply is already on screen, so this cannot un-print it — it makes the reply's last line
    // an error instead of a rate, which is the difference between a user knowing the answer came
    // out of a mapping that moved and not knowing.
    watch.check()?;
    let rate = |n: usize, s: f64| if s > 0.0 { n as f64 / s } else { 0.0 };
    // print-ok: program OUTPUT — `infr run`'s always-on per-turn result line, the same category
    // as `infr bench`'s numbers.
    eprintln!(
        "[prefill {} tok @ {:.0} tok/s ({:.0} ms) | decode {} tok @ {:.1} tok/s]",
        stats.n_prompt,
        rate(stats.n_prompt, stats.prompt_secs),
        stats.prompt_secs * 1000.0,
        stats.n_gen,
        rate(stats.n_gen, stats.decode_secs),
    );
    Ok(())
}

/// Fixed-size scratch region (rows) the live view redraws in place — capped rather than sized to
/// the real terminal so there's no ioctl/terminal-size dependency: worst case on a narrower
/// terminal a long line wraps, which only affects this scratch region's own redraw math, never the
/// surrounding transcript.
const DG_VISUAL_ROWS: usize = 16;
/// Default/fallback column cap per rendered line (item-truncated — see [`DiffusionVisual::cols`]),
/// same conservative-width rationale as [`DG_VISUAL_ROWS`]. A parseable `$COLUMNS` narrower than
/// this clamps `cols` down further (audit finding 2: without that clamp, a narrower real terminal
/// WRAPS a `DG_VISUAL_COLS`-wide line, so the region occupies more than `DG_VISUAL_ROWS` actual
/// terminal rows and the fixed cursor-up math in `step`/`end` desyncs — frames smear into each
/// other instead of overwriting cleanly).
const DG_VISUAL_COLS: usize = 120;

use std::io::{IsTerminal, Write as _};

/// `INFR_DIFFUSION_VISUAL` live denoise canvas view for `infr run` (diffusion-gemma only — see
/// `docs/models/diffusion-gemma.md`, ports the UX idea of the oracle's `--diffusion-visual` without
/// depending on it): per step, decode the block's CURRENT canvas fresh with a throwaway tokenizer
/// ([`infr_llama::chat::OaiRenderer::decode_ids`] — cheap, ≤ canvas_len tokens, no GPU work), render accepted
/// (committed) runs as normal text and not-yet-accepted (still renoising — this sampler has no
/// literal mask token, see `crate::diffusion`'s module doc) runs as a dim `·` placeholder, and
/// redraw a fixed-height region in place (cursor-up + erase, DEC synchronized-update framing) so
/// the terminal never scrolls mid-block.
///
/// The region is reserved LAZILY (the first `step` call after construction, or after the previous
/// region was erased by `end`) and erased every time a block finishes (`run_chat_turn`'s
/// `on_piece`, once per block now — see `DiffusionGemmaChat::generate_impl`'s doc) so that block's
/// permanent transcript text prints cleanly, scrolling up naturally; the NEXT block's first `step`
/// then reserves a fresh region below it. So at any moment at most one region is on screen, and it
/// only ever shows the block currently denoising.
struct DiffusionVisual {
    oai: infr_llama::chat::OaiRenderer,
    /// Rows the previous frame's redraw advanced past the region's top — 0 before the first frame
    /// (mirrors the oracle's `cb_data.vis_prev_rows`).
    prev_rows: usize,
    /// Whether a region is currently reserved on screen. `step` reserves one lazily when this is
    /// `false`; `end` erases the region and clears this back to `false` (a no-op if already
    /// clear — `run_chat_turn` calls `end` unconditionally on every `on_piece` and once more as a
    /// post-turn safety net).
    active: bool,
    /// Column cap for one rendered line, in DISPLAY ITEMS (audit finding 1: never raw chars/bytes
    /// of a pre-rendered ANSI string) — `min(DG_VISUAL_COLS, $COLUMNS - 1)` when `COLUMNS` parses
    /// to something usable, else `DG_VISUAL_COLS`. Best-effort: infr has no ioctl-based terminal
    /// size probe, and `$COLUMNS` is a shell-maintained convention, not guaranteed exported to a
    /// child process — this only ever narrows the conservative default, never widens past it.
    cols: usize,
}

impl DiffusionVisual {
    /// `None` unless `mode` is `"1"` (stdout must be a tty) or `"force"` (bypasses the tty check —
    /// for scripted verification against piped stdout, e.g. `... | tail -20`).
    ///
    /// `mode` is `infr run --diffusion-visual`'s value. This is a CLI PRESENTATION knob, not a
    /// `Config` field: nothing below `main` can observe it, and it steers a terminal
    /// drawing routine rather than the forward. The `INFR_DIFFUSION_VISUAL` spelling survives as
    /// clap's `env` fallback for the flag, so scripts that set it keep working (R2) and the value
    /// still enters through the flag layer, not a `std::env::var` in the middle of `cmd_run`.
    fn new(gguf: &Path, mode: &str, cfg: &Arc<Config>) -> anyhow::Result<Option<Self>> {
        let force = mode == "force";
        if !force && mode != "1" {
            return Ok(None);
        }
        if !force && !std::io::stdout().is_terminal() {
            return Ok(None);
        }
        let cols = std::env::var("COLUMNS")
            .ok()
            .and_then(|v| v.parse::<usize>().ok())
            .and_then(|c| c.checked_sub(1))
            .filter(|&c| c > 0)
            .map(|c| DG_VISUAL_COLS.min(c))
            .unwrap_or(DG_VISUAL_COLS);
        Ok(Some(Self {
            oai: infr_llama::chat::OaiRenderer::open(gguf, cfg.clone())?,
            prev_rows: 0,
            active: false,
            cols,
        }))
    }

    /// Reserve the region: hide the cursor, print `DG_VISUAL_ROWS` blank lines (scrolls once if
    /// already at the bottom, exactly like a normal print would — scrollback stays intact), then
    /// park the cursor back at the region's top.
    fn begin(&mut self) {
        self.prev_rows = 0;
        // print-ok: program OUTPUT — the token-streaming path, which writes stdout raw and takes no
        // lock (see `infr_plat::signal::install_handlers`); `tracing` allocates and locks.
        print!("\x1b[?25l{}", "\n".repeat(DG_VISUAL_ROWS));
        // print-ok: program OUTPUT — the token-streaming path, which writes stdout raw and takes no
        // lock (see `infr_plat::signal::install_handlers`); `tracing` allocates and locks.
        print!("\x1b[{DG_VISUAL_ROWS}A");
        std::io::stdout().flush().ok();
        self.active = true;
    }

    /// Redraw the region for one denoise step — lazily reserving it first (`begin`) if the last
    /// finished block's `on_piece` erased it (or this is the turn's very first step).
    fn step(&mut self, view: infr_llama::diffusion::StepView) {
        if !self.active {
            self.begin();
        }
        // One flat (display_char, is_dim) sequence: accepted runs decode to real text, sanitized
        // per audit finding 3 (`\r` dropped — never jumps the cursor mid-line; `\t` -> a single
        // space, never a literal tab); not-yet-accepted runs render as a dim `·` placeholder.
        // Kept as tagged chars, NOT pre-rendered ANSI text, so the truncation/line-splitting below
        // always operates on DISPLAY items and never raw escape bytes (audit finding 1).
        let mut items: Vec<(char, bool)> = Vec::new();
        let mut i = 0;
        while i < view.canvas.len() {
            if view.accepted[i] {
                let start = i;
                while i < view.canvas.len() && view.accepted[i] {
                    i += 1;
                }
                if let Ok(s) = self.oai.decode_ids(&view.canvas[start..i]) {
                    for c in s.chars() {
                        match c {
                            '\r' => {}                        // dropped: never jump the cursor
                            '\t' => items.push((' ', false)), // one space, never a literal tab
                            _ => items.push((c, false)),
                        }
                    }
                }
            } else {
                let start = i;
                while i < view.canvas.len() && !view.accepted[i] {
                    i += 1;
                }
                for _ in start..i {
                    items.push(('·', true));
                }
            }
        }

        // Split into display lines on '\n' only (audit finding 3's other half — a literal '\n' in
        // decoded text is the sole line-break signal), each capped at `self.cols` ITEMS (audit
        // findings 1/2), then rendered with dim runs balanced one `\x1b[2m`/`\x1b[0m` pair at a
        // time (`render_dim_line`) — never a bare escape fragment, never a leaked dim mode.
        let mut lines: Vec<Vec<(char, bool)>> = vec![Vec::new()];
        for &(c, dim) in &items {
            if c == '\n' {
                lines.push(Vec::new());
            } else {
                lines.last_mut().unwrap().push((c, dim));
            }
        }
        // No header line (user feedback: the "[diffusion] block N step S/M" rows read as
        // noise) — the resolving canvas itself is the progress indicator.
        let _ = (view.block, view.step, view.max_steps, view.committed_before);
        let mut rows: Vec<String> = Vec::new();
        for line in &lines {
            let cut = line.len().min(self.cols);
            rows.push(render_dim_line(&line[..cut]));
        }
        let keep = rows.len().min(DG_VISUAL_ROWS);
        let shown = &rows[rows.len() - keep..];

        // ?7l: auto-wrap OFF for the frame — a too-long line truncates at the margin instead
        // of wrapping to a second physical row, which would desync the fixed-row cursor math
        // (COLUMNS is a shell variable most shells don't export, so the item clamp can't know
        // the real width). Restored (?7h) at frame end.
        let mut frame = String::from("\x1b[?2026h\x1b[?7l"); // begin synchronized update
        if self.prev_rows > 0 {
            frame.push_str(&format!("\x1b[{}A", self.prev_rows));
        }
        frame.push('\r');
        for r in 0..DG_VISUAL_ROWS {
            if let Some(line) = shown.get(r) {
                frame.push_str(line);
            }
            frame.push_str("\x1b[K"); // erase to end of line — clears a shorter previous frame
            if r + 1 < DG_VISUAL_ROWS {
                frame.push('\n');
            }
        }
        frame.push_str("\x1b[?7h\x1b[?2026l"); // auto-wrap back on, end synchronized update
        self.prev_rows = DG_VISUAL_ROWS - 1;
        // print-ok: program OUTPUT — the token-streaming path, which writes stdout raw and takes no
        // lock (see `infr_plat::signal::install_handlers`); `tracing` allocates and locks.
        print!("{frame}");
        std::io::stdout().flush().ok();
    }

    /// Erase the region and restore the cursor, if one is currently reserved (a no-op otherwise —
    /// safe to call unconditionally, e.g. after every finished block AND once more at turn end).
    fn end(&mut self) {
        if !self.active {
            return;
        }
        let mut frame = String::new();
        if self.prev_rows > 0 {
            frame.push_str(&format!("\x1b[{}A", self.prev_rows));
        }
        frame.push_str("\r\x1b[J\x1b[?25h"); // erase from cursor to end of screen, show cursor
                                             // print-ok: program OUTPUT — the token-streaming path, which writes stdout raw and takes no
                                             // lock (see `infr_plat::signal::install_handlers`); `tracing` allocates and locks.
        print!("{frame}");
        std::io::stdout().flush().ok();
        self.prev_rows = 0;
        self.active = false;
    }
}

/// Render one line's `(display_char, is_dim)` items, wrapping each maximal DIM RUN in exactly one
/// `\x1b[2m`/`\x1b[0m` pair — the fix for audit finding 1: the old code truncated a pre-rendered
/// `"\x1b[2m·\x1b[0m"` string by raw `char` count, which could cut an escape sequence in half
/// (printing a literal `[2m` fragment) and/or drop the trailing reset, leaking dim mode into
/// whatever printed next. Operating on tagged items instead of ANSI bytes makes that class of bug
/// unrepresentable: every emitted `\x1b[2m` here is always paired with an `\x1b[0m` on the same
/// line, and truncation (by the caller, before this runs) only ever drops whole items.
fn render_dim_line(items: &[(char, bool)]) -> String {
    let mut out = String::new();
    let mut i = 0;
    while i < items.len() {
        if items[i].1 {
            out.push_str("\x1b[2m");
            while i < items.len() && items[i].1 {
                out.push(items[i].0);
                i += 1;
            }
            out.push_str("\x1b[0m");
        } else {
            while i < items.len() && !items[i].1 {
                out.push(items[i].0);
                i += 1;
            }
        }
    }
    out
}

/// The Metal dense/MoE [`ChatModel`] for run AND serve: the persistent-session seam chat, or —
/// with `INFR_SPEC_DRAFT=<gguf>` — speculative decoding (a small same-tokenizer draft proposes up
/// to `INFR_SPEC_K` tokens per round, default 6; one batched target forward verifies; greedy-only,
/// pays off for ~8B-class targets — issue #16). One selection funnel so run and serve can never
/// disagree on how the Metal model is built.
#[cfg(target_os = "macos")]
fn metal_chat_model(
    gguf: &Path,
    tok: Option<&Path>,
    cfg: &Arc<Config>,
) -> anyhow::Result<Box<dyn infr_llama::chat::ChatModel + Send>> {
    if let Some(draft_path) = cfg.spec.draft.clone() {
        // Spec decode is GREEDY-ONLY: the draft/verify equality check assumes argmax, so a
        // non-zero temperature would reject every correctly-drafted token. This used to be forced
        // by writing `INFR_TEMP=0` into the process (`publish_transitional_greedy`, since
        // deleted); now it is pinned on the VALUE the two models are loaded with, which is where
        // the sampler reads it — the env write had already stopped being observed by anything.
        let cfg = &{
            let mut greedy = (**cfg).clone();
            greedy.sampling.temp = 0.0;
            Arc::new(greedy)
        };
        // Target and draft get the SAME config — a process loading both hands them one value,
        // which is exactly what the shared environment did.
        let target = infr_llama::SeamModel::load_with(gguf, tok, cfg.clone())?;
        let draft = infr_llama::SeamModel::load_with(&draft_path, None, cfg.clone())?;
        // Upper bound on the draft length; the driver adapts the actual k per round to recent
        // acceptance (verify cost scales with rows on this hardware, so over-drafting
        // low-acceptance text costs real time).
        let k = cfg.spec.k;
        let (tb, db) = (
            std::fs::metadata(gguf).map(|m| m.len()).unwrap_or(0),
            std::fs::metadata(&draft_path).map(|m| m.len()).unwrap_or(0),
        );
        if db * 4 > tb {
            tracing::warn!(
                "[spec] warning: draft is more than 1/4 the target's size — \
                 speculation only pays when the target is much larger (see #16)"
            );
        }
        tracing::info!("[metal spec — target + {k}-token draft verify, greedy (sampling.temp=0)]");
        Ok(Box::new(infr_llama::chat::SpecMetalChat::new(
            target, draft, k,
        )))
    } else {
        Ok(Box::new(infr_llama::chat::MetalSeamChat::new(
            infr_llama::SeamModel::load_with(gguf, tok, cfg.clone())?,
        )))
    }
}

/// Serve adapter for the seam-backed [`infr_llama::chat::ChatModel`]s (qwen35 on any backend, dense/MoE on the
/// Vulkan seam or the CPU/Metal reference): renders the FULL OpenAI conversation — including tool
/// specs and prior tool calls/results — through the model's own chat template
/// (`infr_chat::render_chat_oai`, model-independent), generates through the SAME `ChatModel`
/// primitive `infr run`/`bench` drive (persistent session ⇒ per-request suffix-only prefill), and
/// streams through the same `ChatStream` splitter (reasoning/content/auto-parsed tool calls).
/// Grammar-FORCED tool_choice and `response_format` build an llguidance constraint and generate
/// through `generate_constrained` (llama.cpp-parity reliability); auto/none stream through the
/// parser.
/// SERIALISED: the backend is a `&mut`-only `ChatModel` with a single KV session, so concurrent
/// requests take turns behind a `Mutex`. Used for CPU / Metal / diffusion-gemma, which have no
/// multi-slot engine — `cmd_serve` pins those to `--parallel 1` so the queueing is explicit rather
/// than a silent serialisation of a server the user asked to parallelise.
struct SeamGenerator {
    model: std::sync::Mutex<Box<dyn infr_llama::chat::ChatModel + Send>>,
    renderer: infr_llama::chat::OaiRenderer,
    watch: infr_llama::WeightWatch,
    /// The backend label `/status` reports. Fixed at construction: reading anything off `model`
    /// would wait on its lock, which a generation holds for its whole run.
    backend: &'static str,
    /// The model's logits row length (`Config::vocab`), read once at construction for the same
    /// reason: the server's `logit_bias` id check asks for it on the request path.
    vocab: usize,
    /// [`infr_llama::chat::ChatModel::supports_constraint`], read at construction for the same
    /// reason.
    constrains: bool,
    /// [`infr_llama::chat::ChatModel::supports_logprobs`], read at construction for the same
    /// reason: the server asks it on the request path, before queueing, and a generation holds
    /// the model's lock for its whole run.
    logprobs: bool,
    /// [`infr_llama::chat::ChatModel::max_prompt_tokens`], `0` while unknown: read at
    /// construction, after every generation, and whenever a request is prepared while no
    /// generation holds the model (a lazily opened session only knows its size once open), so a
    /// request can be measured against it without waiting on the model's lock.
    max_prompt: std::sync::atomic::AtomicUsize,
}

impl SeamGenerator {
    /// `tok` is the sidecar the model was loaded with, so the renderer encodes with the same
    /// vocabulary.
    fn new(
        gguf_path: &Path,
        tok: Option<&Path>,
        model: Box<dyn infr_llama::chat::ChatModel + Send>,
        backend: &'static str,
        cfg: Arc<Config>,
    ) -> anyhow::Result<Self> {
        Ok(Self {
            backend,
            vocab: model.render_model().config().vocab,
            constrains: model.supports_constraint(),
            logprobs: model.supports_logprobs(),
            max_prompt: model.max_prompt_tokens().unwrap_or(0).into(),
            model: std::sync::Mutex::new(model),
            renderer: infr_llama::chat::OaiRenderer::open_with_tokenizer(gguf_path, tok, cfg)?,
            watch: infr_llama::WeightWatch::open_model(gguf_path)?,
        })
    }
}

/// CONCURRENT: N KV slots on the Vulkan seam, round-robin on the GPU at token granularity — see
/// [`infr_llama::parallel::ParallelSeam`]. The `infr serve --parallel N` default path.
struct ParallelGenerator {
    engine: infr_llama::parallel::ParallelSeam,
    renderer: infr_llama::chat::OaiRenderer,
    watch: infr_llama::WeightWatch,
    /// The model's logits row length, as for [`SeamGenerator`].
    vocab: usize,
}

impl ParallelGenerator {
    /// `tok` is the sidecar the model was loaded with, as for [`SeamGenerator::new`].
    fn new(
        gguf_path: &Path,
        tok: Option<&Path>,
        engine: infr_llama::parallel::ParallelSeam,
        cfg: Arc<Config>,
    ) -> anyhow::Result<Self> {
        Ok(Self {
            vocab: engine.model().config().vocab,
            engine,
            renderer: infr_llama::chat::OaiRenderer::open_with_tokenizer(gguf_path, tok, cfg)?,
            watch: infr_llama::WeightWatch::open_model(gguf_path)?,
        })
    }
}

/// The two things a serve backend must do, so the OpenAI wire logic (rendering, forced tool calls,
/// stop sequences, reasoning/content splitting) lives in ONE place — [`run_chat`] — instead of being
/// duplicated per backend.
trait GenBackend: Send + Sync {
    fn renderer(&self) -> &infr_llama::chat::OaiRenderer;

    /// This backend's weight-file watch, checked once per request in [`run_chat`]. Serving from a
    /// mapping whose file has been overwritten is how a process starts returning confident
    /// nonsense, so a served reply is worth one `fstat`.
    fn weights(&self) -> &infr_llama::WeightWatch;

    /// One token's decoded text and exact bytes, for `logprobs`. `None` leaves the entry empty.
    fn token_text(&self, _id: u32) -> Option<(String, Vec<u8>)> {
        None
    }

    /// Whether `id` is a special token the streamed text leaves out, so its `logprobs` entry
    /// belongs to no returned text.
    fn token_hidden(&self, _id: u32) -> bool {
        false
    }

    /// The reply budget for a request that names none: `sampling.max_new` (`INFR_MAX_NEW`; the
    /// default is `SamplingCfg`'s) off the config this backend's renderer was opened with. A
    /// trait method rather than a free function because the config is per-backend state — and
    /// the default body serves both generators, since both hold the same renderer (`run_chat`
    /// used to read the `INFR_MAX_NEW` variable from the process environment here).
    fn max_new_default(&self) -> usize {
        self.renderer().engine_cfg().sampling.max_new
    }

    /// This sequence's own state: sampling config, abort latch, and (when the engine is
    /// multi-slot) its turn on the GPU baton.
    fn request_ctx(
        &self,
        sampling: infr_llama::sampling::RequestSampling,
    ) -> infr_llama::sampling::RequestCtx;

    /// Whether `generate` honours a constraint here; a request that needs one is refused up front
    /// on a backend that would only fail it mid-generation.
    fn can_constrain(&self) -> bool;

    /// The longest prompt `generate` accepts, if known without waiting on a generation.
    fn max_prompt_tokens(&self) -> Option<usize>;

    fn generate(
        &self,
        prompt: &str,
        max_new: usize,
        constraint: Option<&mut infr_llama::grammar::Constraint>,
        req: &infr_llama::sampling::RequestCtx,
        on_piece: &mut dyn FnMut(&str),
    ) -> anyhow::Result<infr_llama::GenStats>;
}

impl GenBackend for SeamGenerator {
    fn renderer(&self) -> &infr_llama::chat::OaiRenderer {
        &self.renderer
    }

    fn weights(&self) -> &infr_llama::WeightWatch {
        &self.watch
    }

    fn token_text(&self, id: u32) -> Option<(String, Vec<u8>)> {
        self.renderer.token_text(id)
    }

    fn token_hidden(&self, id: u32) -> bool {
        self.renderer.token_is_hidden(id)
    }

    fn request_ctx(
        &self,
        sampling: infr_llama::sampling::RequestSampling,
    ) -> infr_llama::sampling::RequestCtx {
        // No gate: this backend is serialised by the Mutex below, so there is never more than one
        // sequence on the GPU to take turns with.
        infr_llama::sampling::RequestCtx::new(sampling)
    }

    fn can_constrain(&self) -> bool {
        self.constrains
    }

    fn max_prompt_tokens(&self) -> Option<usize> {
        // Refresh from the model when no generation holds it — never wait for one: a session
        // opened since the last read (by a warmup, or a generation that failed) is seen here.
        if let Ok(model) = self.model.try_lock() {
            self.max_prompt.store(
                model.max_prompt_tokens().unwrap_or(0),
                std::sync::atomic::Ordering::Relaxed,
            );
        }
        match self.max_prompt.load(std::sync::atomic::Ordering::Relaxed) {
            0 => None,
            n => Some(n),
        }
    }

    fn generate(
        &self,
        prompt: &str,
        max_new: usize,
        constraint: Option<&mut infr_llama::grammar::Constraint>,
        req: &infr_llama::sampling::RequestCtx,
        on_piece: &mut dyn FnMut(&str),
    ) -> anyhow::Result<infr_llama::GenStats> {
        let mut model = lock_recovered(&self.model);
        let out = match constraint {
            Some(c) => model.generate_constrained(prompt, max_new, c, Some(req), on_piece),
            None => model.generate(prompt, max_new, Some(req), on_piece),
        };
        self.max_prompt.store(
            model.max_prompt_tokens().unwrap_or(0),
            std::sync::atomic::Ordering::Relaxed,
        );
        out
    }
}

/// Take the serialised model even when a previous generation PANICKED while holding it.
///
/// The server survives a panicking generation (`spawn_blocking` turns it into a failed request),
/// but the panic poisons this mutex, and an `expect` here would then fail every later request for
/// the life of the process. A step that unwound half-way can leave the session's record of cached
/// tokens describing work that never happened, so `reset_kv` drops that token/session state before
/// reuse and the next request re-prefills from scratch. That is ALL it resets: state inside the
/// backend that the panic broke (a lock it poisoned, a half-recorded submit) is not repaired, and
/// requests that reach it will keep failing. Clearing the poison makes the reset happen once, not
/// on every later request.
fn lock_recovered(
    m: &std::sync::Mutex<Box<dyn infr_llama::chat::ChatModel + Send>>,
) -> std::sync::MutexGuard<'_, Box<dyn infr_llama::chat::ChatModel + Send>> {
    m.lock().unwrap_or_else(|poisoned| {
        let mut model = poisoned.into_inner();
        tracing::warn!("a previous generation panicked; discarding its KV session");
        model.reset_kv();
        m.clear_poison();
        model
    })
}

impl GenBackend for ParallelGenerator {
    fn renderer(&self) -> &infr_llama::chat::OaiRenderer {
        &self.renderer
    }

    fn weights(&self) -> &infr_llama::WeightWatch {
        &self.watch
    }

    fn token_text(&self, id: u32) -> Option<(String, Vec<u8>)> {
        self.renderer.token_text(id)
    }

    fn token_hidden(&self, id: u32) -> bool {
        self.renderer.token_is_hidden(id)
    }

    fn request_ctx(
        &self,
        sampling: infr_llama::sampling::RequestSampling,
    ) -> infr_llama::sampling::RequestCtx {
        self.engine.request_ctx(sampling)
    }

    fn can_constrain(&self) -> bool {
        true
    }

    /// The runner keeps one row of a slot for the first reply token (see `reply_budget`).
    fn max_prompt_tokens(&self) -> Option<usize> {
        Some(self.engine.max_ctx().saturating_sub(1))
    }

    fn generate(
        &self,
        prompt: &str,
        max_new: usize,
        constraint: Option<&mut infr_llama::grammar::Constraint>,
        req: &infr_llama::sampling::RequestCtx,
        on_piece: &mut dyn FnMut(&str),
    ) -> anyhow::Result<infr_llama::GenStats> {
        self.engine
            .generate(prompt, max_new, constraint, req, |p| on_piece(p))
    }
}

/// Map the validated request params onto the seam's per-request sampling scope. An ABSENT request
/// field stays `None`/neutral, so the decode loop keeps inheriting the CLI's `INFR_TEMP` /
/// `INFR_TOP_K` / `INFR_TOP_P` defaults for it — only an EXPLICIT field overrides.
fn request_sampling(p: &infr_server::GenParams) -> infr_llama::sampling::RequestSampling {
    let defaults = infr_llama::sampling::RequestSampling::default();
    infr_llama::sampling::RequestSampling {
        temp: p.temperature,
        top_k: p.top_k,
        top_p: p.top_p,
        seed: p.seed,
        presence_penalty: p.presence_penalty.unwrap_or(defaults.presence_penalty),
        frequency_penalty: p.frequency_penalty.unwrap_or(defaults.frequency_penalty),
        repeat_penalty: p.repeat_penalty.unwrap_or(defaults.repeat_penalty),
        repeat_last_n: p.repeat_last_n.unwrap_or(defaults.repeat_last_n),
        min_p: p.min_p,
        logit_bias: p.logit_bias.clone(),
        logprobs: p.logprobs.then_some(p.top_logprobs),
    }
}

impl infr_server::ChatGenerator for SeamGenerator {
    /// Only a Vulkan model can be poisoned. The process-wide flag is read because the model sits
    /// behind a lock a generation holds, so its backend cannot be asked directly; the flag is
    /// process-wide, so it also fires for a poisoned device this model does not use.
    fn poisoned(&self) -> bool {
        self.backend == "vulkan" && infr_vulkan::any_backend_poisoned()
    }

    /// Only the backend: the device, context and memory sit behind the model's lock, and the
    /// backends served this way do not expose them through `ChatModel`.
    fn status(&self) -> infr_server::GeneratorStatus {
        infr_server::GeneratorStatus {
            backend: self.backend,
            device: None,
            ctx_per_slot: None,
            memory: None,
        }
    }

    fn vocab_size(&self) -> usize {
        self.vocab
    }

    fn supports_logprobs(&self) -> bool {
        self.logprobs
    }

    fn chat(
        &self,
        messages: &[infr_engine::ChatMessage],
        tools: Option<&serde_json::Value>,
        tool_choice: Option<&str>,
        params: &infr_server::GenParams,
        cancel: &Arc<std::sync::atomic::AtomicBool>,
        on_delta: &mut dyn FnMut(infr_engine::Delta),
    ) -> anyhow::Result<infr_server::ChatOutcome> {
        run_chat(self, messages, tools, tool_choice, params, cancel, on_delta)
    }

    fn prepare(
        &self,
        messages: &[infr_engine::ChatMessage],
        tools: Option<&serde_json::Value>,
        tool_choice: Option<&str>,
        params: &infr_server::GenParams,
    ) -> anyhow::Result<Option<infr_server::PreparedRequest>> {
        prepare_for_server(self, messages, tools, tool_choice, params).map(Some)
    }

    fn chat_prepared(
        &self,
        prepared: infr_server::PreparedRequest,
        messages: &[infr_engine::ChatMessage],
        tools: Option<&serde_json::Value>,
        tool_choice: Option<&str>,
        params: &infr_server::GenParams,
        cancel: &Arc<std::sync::atomic::AtomicBool>,
        on_delta: &mut dyn FnMut(infr_engine::Delta),
    ) -> anyhow::Result<infr_server::ChatOutcome> {
        match prepared.into_state::<Prepared>() {
            Some(p) => run_prepared(self, p, params, cancel, on_delta),
            None => run_chat(self, messages, tools, tool_choice, params, cancel, on_delta),
        }
    }

    fn complete(
        &self,
        prompt: &str,
        params: &infr_server::GenParams,
        cancel: &Arc<std::sync::atomic::AtomicBool>,
        on_text: &mut dyn FnMut(&str),
    ) -> anyhow::Result<infr_server::ChatOutcome> {
        run_completion(self, prompt, params, cancel, on_text, None)
    }

    fn complete_with_logprobs(
        &self,
        prompt: &str,
        params: &infr_server::GenParams,
        cancel: &Arc<std::sync::atomic::AtomicBool>,
        on_text: &mut dyn FnMut(&str),
        on_logprob: &mut dyn FnMut(infr_engine::TokenLogprob),
    ) -> anyhow::Result<infr_server::ChatOutcome> {
        run_completion(self, prompt, params, cancel, on_text, Some(on_logprob))
    }

    fn prepare_completion(&self, prompt: &str) -> anyhow::Result<Option<(u32, Option<u32>)>> {
        Ok(Some(count_completion_tokens(self, prompt)?))
    }
}

impl infr_server::ChatGenerator for ParallelGenerator {
    fn poisoned(&self) -> bool {
        // Always a Vulkan engine, so no backend check as in `SeamGenerator`.
        infr_vulkan::any_backend_poisoned()
    }

    fn status(&self) -> infr_server::GeneratorStatus {
        let vram = self.engine.vram();
        infr_server::GeneratorStatus {
            backend: "vulkan",
            device: Some(self.engine.device_name()),
            ctx_per_slot: Some(self.engine.max_ctx()),
            memory: Some(infr_server::DeviceMemory {
                total_bytes: vram.total,
                available_bytes: vram.available,
                device_total_bytes: vram.device_total(),
                limit_bytes: vram.configured_limit,
                live: vram.live,
                unified: vram.uma,
            }),
        }
    }

    fn vocab_size(&self) -> usize {
        self.vocab
    }

    fn supports_logprobs(&self) -> bool {
        true
    }

    fn chat(
        &self,
        messages: &[infr_engine::ChatMessage],
        tools: Option<&serde_json::Value>,
        tool_choice: Option<&str>,
        params: &infr_server::GenParams,
        cancel: &Arc<std::sync::atomic::AtomicBool>,
        on_delta: &mut dyn FnMut(infr_engine::Delta),
    ) -> anyhow::Result<infr_server::ChatOutcome> {
        run_chat(self, messages, tools, tool_choice, params, cancel, on_delta)
    }

    fn prepare(
        &self,
        messages: &[infr_engine::ChatMessage],
        tools: Option<&serde_json::Value>,
        tool_choice: Option<&str>,
        params: &infr_server::GenParams,
    ) -> anyhow::Result<Option<infr_server::PreparedRequest>> {
        prepare_for_server(self, messages, tools, tool_choice, params).map(Some)
    }

    fn chat_prepared(
        &self,
        prepared: infr_server::PreparedRequest,
        messages: &[infr_engine::ChatMessage],
        tools: Option<&serde_json::Value>,
        tool_choice: Option<&str>,
        params: &infr_server::GenParams,
        cancel: &Arc<std::sync::atomic::AtomicBool>,
        on_delta: &mut dyn FnMut(infr_engine::Delta),
    ) -> anyhow::Result<infr_server::ChatOutcome> {
        match prepared.into_state::<Prepared>() {
            Some(p) => run_prepared(self, p, params, cancel, on_delta),
            None => run_chat(self, messages, tools, tool_choice, params, cancel, on_delta),
        }
    }

    fn complete(
        &self,
        prompt: &str,
        params: &infr_server::GenParams,
        cancel: &Arc<std::sync::atomic::AtomicBool>,
        on_text: &mut dyn FnMut(&str),
    ) -> anyhow::Result<infr_server::ChatOutcome> {
        run_completion(self, prompt, params, cancel, on_text, None)
    }

    fn complete_with_logprobs(
        &self,
        prompt: &str,
        params: &infr_server::GenParams,
        cancel: &Arc<std::sync::atomic::AtomicBool>,
        on_text: &mut dyn FnMut(&str),
        on_logprob: &mut dyn FnMut(infr_engine::TokenLogprob),
    ) -> anyhow::Result<infr_server::ChatOutcome> {
        run_completion(self, prompt, params, cancel, on_text, Some(on_logprob))
    }

    fn prepare_completion(&self, prompt: &str) -> anyhow::Result<Option<(u32, Option<u32>)>> {
        Ok(Some(count_completion_tokens(self, prompt)?))
    }
}

/// The raw prompt as generation will see it (BOS included), in tokens, and the model's prompt
/// budget — what lets the server refuse an over-long completion before it queues for a slot.
fn count_completion_tokens(
    be: &dyn GenBackend,
    prompt: &str,
) -> anyhow::Result<(u32, Option<u32>)> {
    let renderer = be.renderer();
    let n = renderer.count_tokens(&renderer.with_bos(prompt))?;
    let saturate = |n: usize| u32::try_from(n).unwrap_or(u32::MAX);
    Ok((saturate(n), be.max_prompt_tokens().map(saturate)))
}

/// The `/v1/completions` body shared by every serve backend: the raw prompt (plus BOS when the model
/// wants one) is continued as plain text, with stop sequences applied to the decoded stream.
fn run_completion(
    be: &dyn GenBackend,
    prompt: &str,
    params: &infr_server::GenParams,
    cancel: &Arc<std::sync::atomic::AtomicBool>,
    on_text: &mut dyn FnMut(&str),
    mut on_logprob: Option<&mut dyn FnMut(infr_engine::TokenLogprob)>,
) -> anyhow::Result<infr_server::ChatOutcome> {
    be.weights().check()?;
    let prompt = be.renderer().with_bos(prompt);
    // No text and no BOS is no tokens: the request's fault, not the engine failure it would be.
    if prompt.is_empty() {
        return Err(infr_server::ParamError::empty_prompt().into());
    }
    let max_new = params
        .max_tokens
        .map(|v| v as usize)
        .unwrap_or_else(|| be.max_new_default());
    let req = be
        .request_ctx(request_sampling(params))
        .with_tenant(params.tenant)
        .with_tail_flush(!params.stream)
        .with_cancel(cancel.clone());
    let mut stops = infr_server::LogprobStops::new(params.stop.clone());
    let mut send = |out: Vec<infr_server::TokenText>| {
        for run in out {
            if let Some(cb) = on_logprob.as_mut() {
                for lp in run.logprobs {
                    cb(lp);
                }
            }
            if !run.text.is_empty() {
                on_text(&run.text);
            }
        }
    };
    let stats = be
        .generate(&prompt, max_new, None, &req, &mut |piece: &str| {
            send(stops.push(piece, piece_logprobs(be, &req)));
            if stops.hit() {
                req.abort();
            }
        })
        .map_err(|e| {
            // The request's own fault reaches the server as its typed 400: an over-long prompt,
            // or a sampling field this backend refuses.
            context_length_exceeded(&e, "prompt", params.max_tokens.is_some())
                .or_else(|| unsupported_sampling(&e))
                .unwrap_or(e)
        })?;
    send(stops.flush());
    // `finish_reason`/`chat_outcome`, not a copy: `ctx_full` and `natural_stop` decide `length`
    // versus `stop`, and `prompt_tokens` is the WHOLE prompt, cached part included.
    Ok(chat_outcome(
        finish_reason(stops.hit(), &stats, max_new),
        &stats,
    ))
}

/// Tool-call parsing is enabled only when the request offers at least one tool and has not
/// explicitly disabled calls with `tool_choice: "none"`.
fn tool_parsing_allowed(tools: Option<&serde_json::Value>, tool_choice: Option<&str>) -> bool {
    tools
        .and_then(serde_json::Value::as_array)
        .is_some_and(|tools| !tools.is_empty())
        && tool_choice != Some("none")
}

/// The `(name, arguments JSON)` of a grammar-forced tool call body, or `None` when the body is not
/// a JSON object with a string `name` — a constrained decode cut short by `max_tokens` or an abort,
/// which `run_prepared` answers as `length` rather than an error.
/// Absent `arguments` mean an empty object.
fn forced_tool_call(body: &str) -> Option<(String, String)> {
    let body = body.trim().trim_end_matches("</tool_call>").trim();
    let val: serde_json::Value = serde_json::from_str(body).ok()?;
    let name = val.get("name")?.as_str()?.to_string();
    let arguments = val
        .get("arguments")
        .cloned()
        .unwrap_or(serde_json::json!({}));
    Some((name, serde_json::to_string(&arguments).ok()?))
}

/// The entries of the tokens that produced the piece the decode loop is handing over: every one
/// it queued since the previous piece (each token's entry is queued before its text is decoded,
/// and a token that completes no text yet adds no piece of its own), resolved against the
/// tokenizer. A special token the stream leaves out has no text in the reply, so its entry is
/// dropped rather than attached to text it did not produce.
fn piece_logprobs(
    be: &dyn GenBackend,
    req: &infr_llama::sampling::RequestCtx,
) -> Vec<infr_engine::TokenLogprob> {
    req.take_logprobs()
        .into_iter()
        .filter(|lp| !be.token_hidden(lp.token))
        .map(|lp| resolve_logprob(be, lp))
        .collect()
}

/// Fill one token's `text`/`bytes` (and its alternatives') from the backend's tokenizer.
fn resolve_logprob(
    be: &dyn GenBackend,
    mut lp: infr_engine::TokenLogprob,
) -> infr_engine::TokenLogprob {
    if let Some((text, bytes)) = be.token_text(lp.token) {
        lp.text = text;
        lp.bytes = bytes;
    }
    for alt in &mut lp.top {
        if let Some((text, bytes)) = be.token_text(alt.token) {
            alt.text = text;
            alt.bytes = bytes;
        }
    }
    lp
}

/// How one request's reply is generated, decided from the request before anything runs.
enum Plan {
    /// A forced `tool_choice`: the prompt is primed with the `<tool_call>` opener and the call body
    /// is grammar-constrained. Wins over `response_format` — the reply is a call, not content.
    ForcedTool(infr_llama::grammar::Constraint),
    /// `response_format`: the whole reply is grammar-constrained JSON — or tool calls, when `tools`
    /// are offered and callable (`calls`, their declared schemas), as OpenAI allows under
    /// `tool_choice: "auto"`.
    Json {
        constraint: infr_llama::grammar::Constraint,
        calls: Option<infr_engine::ToolSchemas>,
    },
    /// Free text through the reasoning/content/tool-call splitter, parsing tool calls against
    /// `tools`, the declared schemas, when tools are offered and callable (`None` otherwise).
    Free {
        tools: Option<infr_engine::ToolSchemas>,
    },
}

/// A request ready to generate: its prompt, exactly as generation will see it, and how its reply
/// is generated. Built once per request — by [`prepare_for_server`] before the request queues, or
/// by [`run_chat`] for a caller that did not prepare — and consumed by [`run_prepared`].
struct Prepared {
    prompt: String,
    plan: Plan,
}

/// Render the request's prompt and build the constraint it needs.
///
/// A request the backend cannot constrain, or whose schema the grammar engine rejects, fails with
/// a [`infr_server::ParamError`] — a `400` naming the field at fault — never an unconstrained
/// reply.
///
/// `response_format` renders with thinking OFF: its grammar constrains the whole reply to JSON,
/// and the reasoning markers are the model's own special tokens, which that grammar does not
/// model. llama.cpp's server instead lets the model reason first and constrains only what
/// follows, through a per-template reasoning parser this crate does not have.
fn prepare(
    be: &dyn GenBackend,
    messages: &[infr_engine::ChatMessage],
    tools: Option<&serde_json::Value>,
    tool_choice: Option<&str>,
    params: &infr_server::GenParams,
) -> anyhow::Result<Prepared> {
    let need_constraint = |param: &'static str| -> anyhow::Result<()> {
        if be.can_constrain() {
            return Ok(());
        }
        Err(infr_server::ParamError {
            param,
            message: format!(
                "{param} needs grammar-constrained generation, which this model's backend does \
                 not support"
            ),
        }
        .into())
    };
    // Each constraint is checked for first and compiled second: a backend that cannot apply one
    // is refused before any grammar is built for it.
    if infr_llama::grammar::forces_tool_call(tools, tool_choice) {
        need_constraint("tool_choice")?;
    }
    if let Some(constraint) = be
        .renderer()
        .tool_constraint(tools, tool_choice)
        .map_err(|e| grammar_rejected(e, "tools"))?
    {
        refuse_logprobs_with(params, "tool_choice")?;
        let prompt = be
            .renderer()
            .render(messages, tools)
            .map_err(template_refused)?;
        return Ok(Prepared {
            prompt: format!("{prompt}<tool_call>\n"),
            plan: Plan::ForcedTool(constraint),
        });
    }
    let calls = tools
        .filter(|_| tool_parsing_allowed(tools, tool_choice))
        .map(infr_engine::ToolSchemas::from_tools);
    let Some(format) = &params.response_format else {
        return Ok(Prepared {
            prompt: be
                .renderer()
                .render(messages, tools)
                .map_err(template_refused)?,
            plan: Plan::Free { tools: calls },
        });
    };
    need_constraint("response_format")?;
    refuse_logprobs_with(params, "response_format")?;
    let constraint = be
        .renderer()
        .response_constraint(&format.schema(), tools.filter(|_| calls.is_some()))
        .map_err(|e| grammar_rejected(e, "response_format"))?;
    Ok(Prepared {
        prompt: be
            .renderer()
            .render_no_think(messages, tools)
            .map_err(template_refused)?,
        plan: Plan::Json { constraint, calls },
    })
}

/// A grammar-constrained reply is generated through the constrained decode, which has no logprob
/// tap: a request that asked for them is refused here, naming `logprobs`, rather than answered with
/// an empty `logprobs` object it did not ask for.
fn refuse_logprobs_with(
    params: &infr_server::GenParams,
    param: &'static str,
) -> anyhow::Result<()> {
    if !params.logprobs {
        return Ok(());
    }
    Err(infr_server::ParamError {
        param: "logprobs",
        message: format!("logprobs is not supported with {param}"),
    }
    .into())
}

/// A chat template that refused the messages (`raise_exception`: roles that do not alternate, a
/// system message it forbids) as the [`infr_server::ParamError`] naming `messages` with the
/// template's own message; any other error as is.
fn template_refused(e: anyhow::Error) -> anyhow::Error {
    let raised = e
        .downcast_ref::<infr_engine::TemplateError>()
        .and_then(infr_engine::TemplateError::raised);
    match raised {
        Some(message) => infr_server::ParamError {
            param: "messages",
            message: format!("the chat template refused the messages: {message}"),
        }
        .into(),
        None => e,
    }
}

/// A grammar the engine refused, as the [`infr_server::ParamError`] naming the request field at
/// fault — `tools` when a tool's schema is, else `param`; any other error as is.
fn grammar_rejected(e: anyhow::Error, param: &'static str) -> anyhow::Error {
    match e.downcast_ref::<infr_llama::grammar::GrammarRejected>() {
        Some(r) => {
            let param = if r.in_tools { "tools" } else { param };
            infr_server::ParamError {
                param,
                message: format!("{param} cannot be enforced: {r}"),
            }
            .into()
        }
        None => e,
    }
}

/// [`infr_server::ChatGenerator::prepare`] for every serve backend: the request [`prepare`]d once,
/// its prompt counted against the backend's limit, carried to
/// [`infr_server::ChatGenerator::chat_prepared`] so generation renders and builds nothing again.
///
/// The prompt is still tokenized twice — here to count it, and inside the backend, whose
/// `generate` takes text. Handing the ids through would take a token-input path on every backend
/// behind `GenBackend::generate`; a request that is not prepared tokenizes once.
fn prepare_for_server(
    be: &dyn GenBackend,
    messages: &[infr_engine::ChatMessage],
    tools: Option<&serde_json::Value>,
    tool_choice: Option<&str>,
    params: &infr_server::GenParams,
) -> anyhow::Result<infr_server::PreparedRequest> {
    let prepared = prepare(be, messages, tools, tool_choice, params)?;
    let n = be.renderer().count_tokens(&prepared.prompt)?;
    let saturate = |n: usize| u32::try_from(n).unwrap_or(u32::MAX);
    Ok(infr_server::PreparedRequest::new(
        saturate(n),
        be.max_prompt_tokens().map(saturate),
        prepared,
    ))
}

/// The OpenAI chat body for a caller that did not prepare the request: [`prepare`] it, then
/// [`run_prepared`].
fn run_chat(
    be: &dyn GenBackend,
    messages: &[infr_engine::ChatMessage],
    tools: Option<&serde_json::Value>,
    tool_choice: Option<&str>,
    params: &infr_server::GenParams,
    cancel: &Arc<std::sync::atomic::AtomicBool>,
    on_delta: &mut dyn FnMut(infr_engine::Delta),
) -> anyhow::Result<infr_server::ChatOutcome> {
    let prepared = prepare(be, messages, tools, tool_choice, params)?;
    run_prepared(be, prepared, params, cancel, on_delta)
}

/// Generate a [`Prepared`] request, shared by every serve backend: honour a FORCED tool_choice or
/// a `response_format` with the constraint it carries, then stream the reply — through the
/// reasoning/content/tool-call splitter, or for constrained JSON through [`ConstrainedReply`] —
/// with stop sequences applied to the raw text.
///
/// The request's `logit_bias`, `min_p` and penalties shape a constrained reply too: they reach the
/// constrained decode through the same per-request sampling as a free one, and act within what the
/// grammar allows (a bias cannot force a token the grammar forbids).
///
/// Backend-agnostic by construction — all the per-sequence state (sampling, RNG seed, penalties,
/// stop matcher, abort latch) is created HERE, per call, and handed to the backend explicitly. Two
/// concurrent calls therefore share nothing: that is what makes request A's `temperature` unable to
/// leak into request B (the old thread-local could not offer that guarantee once one thread stepped
/// several sequences).
fn run_prepared(
    be: &dyn GenBackend,
    prepared: Prepared,
    params: &infr_server::GenParams,
    cancel: &Arc<std::sync::atomic::AtomicBool>,
    on_delta: &mut dyn FnMut(infr_engine::Delta),
) -> anyhow::Result<infr_server::ChatOutcome> {
    // Refuse before generating, not after: once the weight file has been overwritten under the
    // mapping this process cannot produce a trustworthy reply, and a served answer carries no
    // sign that anything was wrong. One `fstat` per request, on the request thread. See
    // `infr_gguf::watch` for what this can and cannot see.
    be.weights().check()?;
    let Prepared { prompt, plan } = prepared;
    // The request's `max_tokens`/`max_completion_tokens` wins; `sampling.max_new` is the
    // server-side default for requests that don't set one (see `GenBackend::max_new_default`).
    let max_new = params
        .max_tokens
        .map(|v| v as usize)
        .unwrap_or_else(|| be.max_new_default());
    // THIS sequence's own sampling (temperature/top_p/top_k/seed/penalties) + abort latch + GPU
    // turn. Owned by this call — not installed anywhere ambient — so it cannot be observed by,
    // or leak into, any other in-flight request. The server's `cancel` (client disconnect or
    // deadline) is linked in rather than copied from a piece callback, so it also stops a
    // prefill that has not produced a piece yet.
    let req = be
        .request_ctx(request_sampling(params))
        .with_tenant(params.tenant)
        .with_tail_flush(!params.stream)
        .with_cancel(cancel.clone());
    // A failure that is the request's fault, as the typed error serve answers `400`; `param` is
    // the field whose constraint a backend without grammar support could not apply, `None` for an
    // unconstrained reply.
    let refusal = |e: &anyhow::Error, param: Option<&'static str>| {
        context_length_exceeded(e, "messages", params.max_tokens.is_some())
            .or_else(|| unsupported_sampling(e))
            .or_else(|| unsupported_constraint(e, param?))
    };
    match plan {
        // Forced tool_choice ("required"/named): the grammar-constrained call body (the same
        // llguidance machinery as the bespoke path — grammar::constrained_step runs inside the
        // seam decode), parsed from the primed `<tool_call>` opener on. A forced choice is a
        // contract: the reply carries the requested call or no call at all, never ordinary text
        // in its place. A call cut off before it was complete (`max_tokens`, a full context, a
        // deadline or a hang-up after prefill) is a `200` with `finish_reason: "length"` and no
        // call, as for `Plan::Json`; a grammar that got stuck, or let EOS end the call early, is a
        // server error.
        Plan::ForcedTool(mut constraint) => {
            let mut body = String::new();
            let gstats = be
                .generate(
                    &prompt,
                    max_new,
                    Some(&mut constraint),
                    &req,
                    &mut |p: &str| body.push_str(p),
                )
                .map_err(|e| {
                    refusal(&e, Some("tool_choice"))
                        .unwrap_or_else(|| anyhow::anyhow!("forced tool call failed: {e}"))
                })?;
            if gstats.grammar_stuck {
                // The call grammar is ours, built from the tools' schemas: one that allows
                // nothing before the call is complete is the server's fault, not the client's.
                return Err(anyhow::anyhow!(
                    "forced tool call grammar allowed no token after {} generated",
                    gstats.n_gen
                ));
            }
            let Some((name, arguments)) = forced_tool_call(&body) else {
                // Cut short by the budget, a full context, a deadline or a hang-up: no call
                // came out, and no partial text goes out in its place. Anything else is the
                // grammar letting EOS through mid-call, which is the server's bug.
                let cut = finish_reason(false, &gstats, max_new) == infr_server::Finish::Length
                    || cancel.load(std::sync::atomic::Ordering::Relaxed);
                return if cut {
                    Ok(chat_outcome(infr_server::Finish::Length, &gstats))
                } else {
                    Err(anyhow::anyhow!(
                        "forced tool call did not produce a parseable call"
                    ))
                };
            };
            on_delta(infr_engine::Delta::ToolCall { name, arguments });
            Ok(chat_outcome(infr_server::Finish::ToolCalls, &gstats))
        }
        // `response_format`: the constrained reply streams as content as it is decided, or —
        // when the model took the grammar's tool-call branch — fires as calls at the end. A
        // reply cut short (`max_tokens`, a stop sequence) keeps what it produced and says why.
        Plan::Json {
            mut constraint,
            calls,
        } => {
            let mut stops = infr_server::StopMatcher::new(params.stop.clone());
            let mut reply = ConstrainedReply::new(calls);
            let stats = be
                .generate(
                    &prompt,
                    max_new,
                    Some(&mut constraint),
                    &req,
                    &mut |piece| {
                        reply.push(&stops.push(piece), &mut *on_delta);
                        if stops.hit() {
                            req.abort();
                        }
                    },
                )
                .map_err(|e| refusal(&e, Some("response_format")).unwrap_or(e))?;
            if stats.grammar_stuck {
                // The grammar compiled, so the request is not at fault: a schema that accepts
                // nothing is refused when it compiles (a `400`), never as a stuck decode.
                return Err(anyhow::anyhow!(
                    "response_format grammar allowed no token after {} generated",
                    stats.n_gen
                ));
            }
            reply.push(&stops.flush(), &mut *on_delta);
            let finish = if reply.finish(on_delta) {
                infr_server::Finish::ToolCalls
            } else {
                finish_reason(stops.hit(), &stats, max_new)
            };
            Ok(chat_outcome(finish, &stats))
        }
        Plan::Free { tools } => {
            let mut stream = infr_engine::ChatStream::new(
                tools,
                infr_engine::thinking_enabled(be.renderer().engine_cfg()),
            );
            // Stop sequences run on the RAW decoded text, BEFORE the reasoning/tool splitter — so
            // a stop string that spans two tokens still fires, and a partial stop prefix is held
            // back instead of being streamed out (see `StopMatcher`). A hit latches an abort on
            // THIS sequence's own `RequestCtx`, which its decode loop polls after the current
            // token. The matcher and the latch are both per-call locals, so N concurrent requests
            // each stop on their OWN stop strings and nobody else's.
            let mut stops = infr_server::LogprobStops::new(params.stop.clone());
            let stats = {
                let od = &mut *on_delta;
                // Template-prefilled thinking (the PROMPT ends with the `<think>` opener): inject
                // a synthetic opener so the splitter emits the head as Reasoning deltas,
                // mirroring `Chat::turn` — run and serve expose thinking identically.
                if infr_engine::prompt_prefills_think(&prompt) {
                    stream.push("<think>", &mut *od);
                }
                let mut send =
                    |out: Vec<infr_server::TokenText>, od: &mut dyn FnMut(infr_engine::Delta)| {
                        for run in out {
                            stream.push_with_logprobs(&run.text, run.logprobs, od);
                        }
                    };
                let stats = be
                    .generate(&prompt, max_new, None, &req, &mut |piece: &str| {
                        send(stops.push(piece, piece_logprobs(be, &req)), &mut *od);
                        // A stop sequence hit aborts THIS sequence's decode at its next poll,
                        // freeing the GPU slot promptly (the server's `cancel` already reaches it
                        // through `req`).
                        if stops.hit() {
                            req.abort();
                        }
                    })
                    .map_err(|e| refusal(&e, None).unwrap_or(e))?;
                // No stop fired: whatever the matcher was holding back was never a stop prefix.
                send(stops.flush(), &mut *od);
                stats
            };
            stream.finish(on_delta);
            Ok(chat_outcome(
                finish_reason(stops.hit(), &stats, max_new),
                &stats,
            ))
        }
    }
}

/// A backend's [`infr_llama::grammar::ConstraintUnsupported`] — a model that does not implement
/// constrained generation — as the [`infr_server::ParamError`] serve answers `400`, naming
/// `param`, the field that asked for the constraint.
fn unsupported_constraint(e: &anyhow::Error, param: &'static str) -> Option<anyhow::Error> {
    e.downcast_ref::<infr_llama::grammar::ConstraintUnsupported>()?;
    Some(
        infr_server::ParamError {
            param,
            message: format!("{e}: this request needs grammar-constrained generation"),
        }
        .into(),
    )
}

/// The text a model emits to open a Hermes tool call — the `response_format` grammar's call
/// branch, and the opener the forced tool path primes.
const TOOL_CALL_OPEN: &str = "<tool_call>";

/// Routes a `response_format` reply: content as it arrives, or — when the grammar let the model
/// call tools and it did — calls, parsed once the reply ends. The grammar admits exactly those two
/// shapes, so the first non-blank text decides which one this is.
///
/// Deliberately not `ChatStream`: its reasoning markers and bare-JSON call detection would misread
/// a JSON answer that contains the text `<think>`, or happens to be shaped like a call.
struct ConstrainedReply {
    /// `None` until the reply's first non-blank text decides; then whether it is calls. Decided
    /// from the start when the grammar has no call branch.
    calls: Option<bool>,
    /// Text not yet sent: everything so far while undecided, the whole reply for calls.
    held: String,
    /// The declared tools the call block is parsed against (empty when the grammar has no call
    /// branch, and then never consulted).
    tools: infr_engine::ToolSchemas,
}

impl ConstrainedReply {
    fn new(tools: Option<infr_engine::ToolSchemas>) -> Self {
        Self {
            calls: tools.is_none().then_some(false),
            held: String::new(),
            tools: tools.unwrap_or_default(),
        }
    }

    fn push(&mut self, text: &str, on_delta: &mut dyn FnMut(infr_engine::Delta)) {
        if text.is_empty() {
            return;
        }
        if self.calls == Some(false) {
            on_delta(infr_engine::Delta::Content(text.to_string()));
            return;
        }
        self.held.push_str(text);
        if self.calls.is_some() {
            return;
        }
        let head = self.held.trim_start();
        if head.starts_with(TOOL_CALL_OPEN) {
            self.calls = Some(true);
        } else if !TOOL_CALL_OPEN.starts_with(head) {
            self.calls = Some(false);
            on_delta(infr_engine::Delta::Content(std::mem::take(&mut self.held)));
        }
    }

    /// Send what is held. Returns whether tool calls were sent. A call block that does not parse
    /// (cut off by `max_tokens`) is sent as content, as an unforced reply's would be.
    fn finish(self, on_delta: &mut dyn FnMut(infr_engine::Delta)) -> bool {
        if self.held.is_empty() {
            return false;
        }
        if self.calls == Some(true) {
            let (rest, calls) = infr_engine::parse_hermes_tool_calls(&self.held, &self.tools);
            if !calls.is_empty() {
                if !rest.trim().is_empty() {
                    on_delta(infr_engine::Delta::Content(rest));
                }
                for call in calls {
                    on_delta(infr_engine::Delta::ToolCall {
                        name: call.name,
                        arguments: serde_json::to_string(&call.arguments)
                            .expect("serde_json::Value always serializes"),
                    });
                }
                return true;
            }
        }
        on_delta(infr_engine::Delta::Content(self.held));
        false
    }
}

/// Why an unforced reply ended. A stop sequence is `stop`; a reply that used its whole budget is
/// `length` — whether that budget was the request's `max_new` or the smaller room the engine found
/// left in the context (`ctx_full`). Reporting the second as `stop` tells the client a truncated
/// answer is complete. A reply that ended on EOS is `stop` even when the EOS was its last allowed
/// token (`natural_stop`; backends that do not report it fall back to the count).
fn finish_reason(
    stop_hit: bool,
    stats: &infr_llama::GenStats,
    max_new: usize,
) -> infr_server::Finish {
    if stop_hit {
        infr_server::Finish::Stop
    } else if !stats.natural_stop && (stats.n_gen >= max_new || stats.ctx_full) {
        infr_server::Finish::Length
    } else {
        infr_server::Finish::Stop
    }
}

/// The wire outcome of one generation. `prompt_tokens` is the WHOLE prompt (OpenAI's
/// `usage.prompt_tokens`), not just the suffix a KV prefix-cache hit left to prefill.
fn chat_outcome(
    finish: infr_server::Finish,
    stats: &infr_llama::GenStats,
) -> infr_server::ChatOutcome {
    infr_server::ChatOutcome {
        finish,
        prompt_tokens: (stats.n_prompt + stats.n_cached) as u32,
        completion_tokens: stats.n_gen as u32,
        cached_tokens: stats.n_cached as u32,
    }
}

/// A backend's [`infr_llama::sampling::UnsupportedSampling`] as the server's
/// [`infr_server::ParamError`], which it answers `400` naming the field; `None` for any other
/// error.
fn unsupported_sampling(e: &anyhow::Error) -> Option<anyhow::Error> {
    let u = e.downcast_ref::<infr_llama::sampling::UnsupportedSampling>()?;
    Some(
        infr_server::ParamError {
            param: u.param,
            message: u.to_string(),
        }
        .into(),
    )
}

/// The engine's [`infr_llama::ContextOverflow`] as the server's typed
/// [`infr_server::ContextLengthExceeded`], which it answers `400 context_length_exceeded` instead
/// of `500`; `None` for any other error.
///
/// The wording is the server's (`ContextLengthExceeded`'s constructors), naming `input`, the
/// request field the prompt came from: `messages` for a chat turn, `prompt` for a raw completion.
/// Lowering `max_tokens` is suggested only when the client set it and it is part of the overflow.
/// The length quoted is the usable one: the engine keeps a row of the context in reserve, so a
/// request the size of the whole context is refused too, and quoting the full size would read as
/// "fits".
fn context_length_exceeded(
    e: &anyhow::Error,
    input: &str,
    client_set_max_tokens: bool,
) -> Option<anyhow::Error> {
    let o = e.downcast_ref::<infr_llama::ContextOverflow>()?;
    let usable = o.max_ctx.saturating_sub(1);
    Some(
        if o.gen == 0 {
            infr_server::ContextLengthExceeded::prompt_too_long(input, usable, o.prompt)
        } else {
            infr_server::ContextLengthExceeded::reply_too_long(
                input,
                usable,
                o.prompt,
                o.gen,
                client_set_max_tokens,
            )
        }
        .into(),
    )
}

/// `infr bench --workload`, parsed and its text read before any model loads, so a mistyped
/// workload or an unreadable file fails before the load does.
enum WorkloadArg {
    LlamaBench,
    Text {
        label: String,
        text: std::borrow::Cow<'static, str>,
    },
}

impl WorkloadArg {
    fn parse(arg: &str) -> anyhow::Result<Self> {
        if arg == "llama-bench" {
            return Ok(Self::LlamaBench);
        }
        if arg == "text" {
            return Ok(Self::Text {
                label: arg.to_string(),
                text: std::borrow::Cow::Borrowed(infr_llama::BENCH_TEXT_BUILTIN),
            });
        }
        match arg.strip_prefix("text:") {
            Some(path) if !path.is_empty() => Ok(Self::Text {
                label: arg.to_string(),
                text: std::borrow::Cow::Owned(
                    std::fs::read_to_string(path)
                        .with_context(|| format!("--workload {arg}: reading {path}"))?,
                ),
            }),
            _ => {
                anyhow::bail!("--workload takes `llama-bench`, `text` or `text:FILE`, not `{arg}`")
            }
        }
    }

    /// The workload `model` runs: a text tokenized by its own tokenizer.
    fn load(&self, model: &infr_llama::SeamModel) -> anyhow::Result<infr_llama::BenchWorkload> {
        match self {
            Self::LlamaBench => Ok(infr_llama::BenchWorkload::LlamaBench),
            Self::Text { label, text } => model.bench_text(label.clone(), text),
        }
    }
}

/// Benchmark prefill (pp) or decode (tg) tok/s with the same -p/-n/-d/-r interface as
/// `llama-bench`, so `infr bench` and `llama-bench` are directly comparable: by default it feeds
/// `llama-bench`'s workload (random ids everywhere, the decode included), which matters on a
/// routed-expert model, where the ids choose the experts (`infr_llama::BenchWorkload`).
/// `prefill_chunk` policy for the prefill batching (the engine's real path).
#[allow(clippy::too_many_arguments)]
fn cmd_bench(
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
const MTP_SENTENCE: &str = "The quick brown fox jumps over the lazy dog. ";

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
#[allow(clippy::too_many_arguments)]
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
/// Backlog B6: on this hardware a prefill average is reproducible to a few percent and a
/// single leg can be 9% off, so an average alone cannot tell a real 3% win from noise. The spread
/// can, and it costs nothing to print — the samples are already in hand. Empty/one-sample input
/// gives an empty string (nothing to say).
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
/// indistinguishable from a resident one (backlog B-PP-SLOW-RUNS).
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
#[allow(clippy::too_many_arguments)]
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
#[allow(clippy::too_many_arguments)]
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
        let mut samples = Vec::with_capacity(reps);
        for _ in 0..reps {
            let reset_measured = if let Some(warm_prompt) = shape.depth_warm_prompt {
                let _ = model.bench_metal(&mut sess, &workload, warm_prompt, 0, true, false)?;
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
#[allow(clippy::too_many_arguments)]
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
struct DgBenchResult {
    pp_ts: f64,
    /// n_gen / decode_secs — end-to-end, THIS run's own step count. NOT apples-to-apples across
    /// implementations (entropy-bound step counts are content/impl-sensitive) — see the compare
    /// arm's dg-step/dg-e2e comment for why `parallel_ts` is the metric that ratio is built on.
    gen_ts: f64,
    /// canvas_length * steps / decode_secs — the in-step-parallel rate: the number that reflects
    /// actual forward-pass work regardless of how many steps the entropy-bound sampler took.
    /// Directly comparable to llama.cpp's own `llama-diffusion-cli` "in-step parallel N tok/s".
    parallel_ts: f64,
    steps: f64,
    last_np: usize,
    last_ng: usize,
}

/// Core diffusion-gemma decode loop (Phase 4, `docs/models/diffusion-gemma.md`): drives
/// `crate::diffusion::diffusion_generate` directly over a persistent
/// `DiffusionGemmaCpuSession`/`DiffusionGemmaVulkanSession` — the SAME primitive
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
#[allow(clippy::too_many_arguments)]
fn dg_bench_run(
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
#[allow(clippy::too_many_arguments)]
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

/// The recurring "where are we behind llama.cpp" survey: for EVERY model given, measure
/// pp512 (prefill), tg128 (decode) and tg64 at `--sweep-depth` on both tools, print the matrix
/// as it fills (a sweep is long — partial results beat silence), and finish with the ratios
/// ranked worst-first so the next perf target is the top of the list.
#[allow(clippy::too_many_arguments)]
fn cmd_compare_sweep(
    models: &[String],
    depth: usize,
    dev: &str,
    ngl: usize,
    threads: usize,
    reps: usize,
    ubatch: usize,
    llama_bench: &str,
    cfg: &Arc<Config>,
    globals: &[std::ffi::OsString],
) -> anyhow::Result<()> {
    const METRICS: [&str; 4] = ["pp512", "tg128", "tg64@d", "pp4@d"];
    // print-ok: program OUTPUT — an `infr compare` result table row; users pipe and diff it.
    println!(
        "\n{:<22} {:<10} | {:>9} | {:>9} | {:>10}",
        "model", "metric", "infr", "llama.cpp", "infr/llama"
    );
    // print-ok: program OUTPUT — an `infr compare` result table row; users pipe and diff it.
    println!("{:-<23}{:-<11}+{:-<11}+{:-<11}+{:-<12}", "", "", "", "", "");
    // (model, metric, infr, llama, ratio) for the ranked summary.
    let mut rows: Vec<(String, String, f64, f64)> = Vec::new();
    for model in models {
        // `Path`, not a split on `/`: a Windows `.gguf` path separates with `\`.
        let short = std::path::Path::new(model)
            .file_name()
            .and_then(|s| s.to_str())
            .unwrap_or(model);
        // Cooldown between models to reduce thermal skew across the sweep.
        std::thread::sleep(std::time::Duration::from_secs(10));
        let mb = match ModelBench::new(
            model,
            dev,
            ngl,
            threads,
            reps,
            ubatch,
            llama_bench,
            cfg.clone(),
            globals,
        ) {
            Ok(mb) => mb,
            Err(e) => {
                // print-ok: program OUTPUT — an `infr compare` result table row; users pipe and diff it.
                println!("{short:<22} {:<10} | resolve failed: {e}", "-");
                continue;
            }
        };
        // diffusion-gemma (Phase 4/E): entirely different measurement shape (no upstream
        // llama-bench support — see `ModelBench::is_dg`'s doc comment), so it prints its own two
        // rows and skips the standard pp/tg/mtp metrics below entirely.
        if mb.is_dg {
            print_dg_sweep_rows(&mb, short, &mut rows);
            continue;
        }
        let ds = depth.to_string();
        // pp4@d: the tiny-suffix-turn shape (m=2..8 Linears at session depth) — the multi-row
        // GEMV / spec-verify path; invisible in pp512/tg but it IS multi-turn serve TTFT.
        let runs: [(&str, Vec<&str>, (usize, usize)); 4] = [
            ("pp512", vec!["-p", "512", "-n", "0"], (512, 0)),
            ("tg128", vec!["-p", "0", "-n", "128"], (0, 128)),
            (METRICS[2], vec!["-p", "0", "-n", "64", "-d", &ds], (0, 64)),
            (METRICS[3], vec!["-p", "4", "-n", "0", "-d", &ds], (4, 0)),
        ];
        for (metric, args, (np, ng)) in runs {
            let metric_label = if metric.ends_with("@d") {
                format!("{metric}{depth}") // "tg64@d" -> "tg64@d4096"
            } else {
                metric.to_string()
            };
            // Cooldown between metric pairs (infr + llama.cpp) to reduce thermal coupling.
            std::thread::sleep(std::time::Duration::from_secs(10));
            // A cold/low-power GPU can flub Vulkan device init on the first subprocess launch
            // after a while-idle; one retry absorbs that without forcing a manual re-run of the
            // whole sweep for one bad cell.
            let mut iv = mb.infr(&args);
            if let Err(e) = &iv {
                tracing::warn!("infr bench failed ({short} {metric_label}), retrying once: {e:#}");
                std::thread::sleep(std::time::Duration::from_secs(3));
                iv = mb.infr(&args);
            }
            let mut lv = mb.llama(np, ng, &args);
            if lv.is_none() {
                tracing::warn!("llama-bench failed ({short} {metric_label}), retrying once");
                std::thread::sleep(std::time::Duration::from_secs(3));
                lv = mb.llama(np, ng, &args);
            }
            print_sweep_cell(
                short,
                &metric_label,
                iv,
                lv,
                &format!("infr bench failed ({short} {metric_label})"),
                &mut rows,
            );
        }
        // mtp column (issue #33, phase 4): infr-vs-llama at the SAME tg128 shape above, but with
        // both tools' MTP spec decode on — MTP-capable models only (the cell costs one llama-cli
        // run + one infr mtp run; every other model prints a blank row instantly, keeping the
        // sweep's runtime dominated by the 4 metrics above, not this column).
        let metric_label = "mtp128".to_string();
        // MTP is PARKED (`infr_llama::mtp::mtp_enabled`'s doc) — the column stays in the table shape
        // (a blank row, same as any model without a head) so the sweep archive's columns keep lining
        // up with older archives, but neither engine is measured.
        if should_compare_mtp(mb.has_mtp_head()) {
            let iv = mb.infr_mtp(&["-p", "0", "-n", "128"]);
            let lv = mb.llama_cli_mtp(128);
            print_sweep_cell(
                short,
                &metric_label,
                iv,
                lv,
                &format!("infr mtp bench failed ({short})"),
                &mut rows,
            );
        } else {
            // print-ok: program OUTPUT — an `infr compare` result table row; users pipe and diff it.
            println!(
                "{short:<22} {metric_label:<10} | {:>9} | {:>9} | {:>10}",
                "-", "-", "-"
            );
        }
    }
    // Worst-first: the top of this list is the next perf target. NaN-safe (`total_cmp`) so a single
    // malformed subprocess-JSON value (→ a NaN ratio) sorts to the end instead of panicking the
    // `partial_cmp().unwrap()` and discarding the whole sweep's results.
    rows.sort_by(|a, b| nan_safe_ratio_cmp(a.2 / a.3, b.2 / b.3));
    // print-ok: program OUTPUT — an `infr compare` result table row; users pipe and diff it.
    println!("\nBIGGEST GAPS (infr/llama, worst first):");
    for (m, metric, i, l) in rows.iter().take(10) {
        // print-ok: program OUTPUT — an `infr compare` result table row; users pipe and diff it.
        println!("  {:>5.2}x  {m:<22} {metric:<10} ({i:.0} vs {l:.0})", i / l);
    }
    Ok(())
}

/// `llama-cli`'s MTP arm has no JSON output (unlike `llama-bench -o json`) — it prints
/// `[ Prompt: X t/s | Generation: Y t/s ]` at exit, so pull the LAST `Generation: <float> t/s`
/// occurrence out of its combined stdout+stderr by hand (no regex dependency for one float). The
/// LAST match matters: some llama.cpp builds print an interim perf line before the final summary.
fn parse_llama_cli_gen_rate(output: &str) -> Option<f64> {
    const NEEDLE: &str = "Generation:";
    let mut last = None;
    let mut rest = output;
    while let Some(idx) = rest.find(NEEDLE) {
        let after = rest[idx + NEEDLE.len()..].trim_start();
        let end = after
            .find(|c: char| !(c.is_ascii_digit() || c == '.'))
            .unwrap_or(after.len());
        if let Ok(v) = after[..end].parse::<f64>() {
            last = Some(v);
        }
        rest = &rest[idx + NEEDLE.len()..];
    }
    last
}

fn compare_infr_dev(dev: &str) -> &str {
    if dev.eq_ignore_ascii_case("MTL0") {
        "metal"
    } else {
        dev
    }
}

/// How much of a failed `infr bench` child's stderr its compare cell reports: the end, where the
/// error is, rather than every log line before it.
const BENCH_STDERR_LINES: usize = 5;

/// One model's infr-vs-llama.cpp bench harness: resolves the shared model ref once and shells
/// out to `infr bench --json` / `llama-bench -o json` with MATCHED flags. Both the deep
/// coding-agent scenarios (`cmd_compare`) and the multi-model survey (`cmd_compare_sweep`) run
/// through this, so the two tools are always measured identically.
struct ModelBench {
    exe: PathBuf,
    model: String,
    /// The resolved local GGUF path — `llama-cli`'s MTP arm (issue #33, phase 4) shells the
    /// binary directly (no `llama-bench` JSON plumbing for spec decode: `llama-bench` doesn't run
    /// spec at all), so it needs a real `-m <path>` regardless of whether `model` was an `-hf` ref.
    gguf_path: PathBuf,
    /// Sidecar tokenizer.json beside the GGUF, if any — DG's compare arm (`dg_infr`) loads the
    /// model in-process (`dg_bench_run`) rather than shelling out, so it needs this the same way
    /// `cmd_bench`/`cmd_run` do (see `resolve`'s doc comment).
    tok_path: Option<PathBuf>,
    /// arch=diffusion-gemma (Phase 4/E, `docs/models/diffusion-gemma.md`): gates the DG rows in
    /// `cmd_compare`/`cmd_compare_sweep` — no upstream-merged `llama-bench` support exists for
    /// this arch, so it takes a completely different pair of measurement paths (`dg_infr` +
    /// `llama_diffusion`) instead of the standard `infr`/`llama` pp/tg arms.
    is_dg: bool,
    llama_model_args: Vec<String>,
    llama_bench: String,
    dev: String,
    ngl: usize,
    threads: usize,
    reps: usize,
    ubatch: usize,
    /// The resolved process configuration. Only the DG arm needs it — [`dg_infr`](Self::dg_infr)
    /// runs `dg_bench_run` IN-PROCESS (every other arm shells out to `infr bench`, which resolves
    /// its own), and that function takes `sampling.ignore_eos` / `sampling.seed` from a
    /// `Config` rather than from the environment.
    cfg: Arc<Config>,
    /// This invocation's `--config` / `--set` flags ([`global_flag_args`]), handed to every
    /// `infr bench` child so it measures under the same configuration as the in-process arm.
    globals: Vec<std::ffi::OsString>,
}

impl ModelBench {
    #[allow(clippy::too_many_arguments)]
    fn new(
        model: &str,
        dev: &str,
        ngl: usize,
        threads: usize,
        reps: usize,
        ubatch: usize,
        llama_bench: &str,
        cfg: Arc<Config>,
        globals: &[std::ffi::OsString],
    ) -> anyhow::Result<Self> {
        let exe = std::env::current_exe().context("locating the infr binary")?;
        // infr and llama.cpp share the HF Hub cache and the same `org/repo:quant` ref grammar, so
        // hand BOTH tools the same reference: `infr bench` takes `model` verbatim, and llama-bench
        // gets the matching `-hf`/`--hf-file` (or `-m` for a local path). Pull once up front so
        // `--offline` holds.
        let (resolved, tok_path) = resolve(model, &cfg)?;
        // diffusion-gemma (Phase 4/E, docs/models/diffusion-gemma.md): the arch's PR isn't merged into
        // mainline llama.cpp, so `llama-bench` can't run it — but the reference fork at
        // `~/Projects/mxaddict/llama.cpp-dg` builds `llama-diffusion-cli`, which IS a usable
        // oracle (see `ModelBench::llama_diffusion`/`llama_diffusion_cli_path`). `is_dg` routes
        // `cmd_compare`/`cmd_compare_sweep` to the DG-shaped measurement pair instead of bailing.
        let is_dg = infr_llama::diffusion::is_diffusion_gemma(&resolved);
        let llama_model_args: Vec<String> = match infr_hub::ModelRef::parse(model)? {
            infr_hub::ModelRef::Repo { repo, sel } => {
                let mut a = vec!["--offline".to_string()];
                match sel {
                    None => a.extend(["-hf".into(), repo]),
                    Some(s) if s.to_lowercase().ends_with(".gguf") => {
                        a.extend(["--hf-repo".into(), repo, "--hf-file".into(), s])
                    }
                    Some(s) => a.extend(["-hf".into(), format!("{repo}:{s}")]),
                }
                a
            }
            infr_hub::ModelRef::Path(_) => {
                vec!["-m".to_string(), resolved.to_string_lossy().into_owned()]
            }
        };
        Ok(Self {
            exe,
            model: model.to_string(),
            gguf_path: resolved,
            tok_path,
            is_dg,
            llama_model_args,
            llama_bench: llama_bench.to_string(),
            dev: dev.to_string(),
            ngl,
            threads,
            reps,
            ubatch,
            cfg,
            globals: globals.to_vec(),
        })
    }

    /// Whether this model's GGUF ships an MTP head (issue #33, phase 4) — gates the extra
    /// `mtp`/`MTP DECODE` measurements in `cmd_compare`/`cmd_compare_sweep` so non-MTP models pay
    /// nothing extra.
    fn has_mtp_head(&self) -> bool {
        infr_llama::mtp::has_mtp_head(&self.gguf_path)
    }

    /// Run `infr bench --json` and return the parsed row object (`[{"avg_ts": .., ..}]`'s first
    /// element) — shared by [`infr`](Self::infr) (`avg_ts`) and [`infr_mtp`](Self::infr_mtp)
    /// (`mtp_ts`), so both read one shelled-out call's worth of plumbing.
    fn infr_json(&self, args: &[&str]) -> anyhow::Result<serde_json::Value> {
        let out = self
            .bench_command(args)
            .output()
            .context("running `infr bench`")?;
        // A failed child is that cell's error, with what it said: reading its (empty) stdout as
        // JSON instead reported only "parsing infr bench output" and threw the cause away.
        if !out.status.success() {
            let stderr = String::from_utf8_lossy(&out.stderr);
            let tail: Vec<&str> = stderr
                .trim_end()
                .lines()
                .rev()
                .take(BENCH_STDERR_LINES)
                .collect();
            anyhow::bail!(
                "`infr bench` failed ({}): {}",
                out.status,
                tail.into_iter().rev().collect::<Vec<_>>().join("\n")
            );
        }
        serde_json::from_slice(&out.stdout).with_context(|| {
            format!(
                "parsing infr bench output: {}",
                String::from_utf8_lossy(&out.stdout)
            )
        })
    }

    /// The `infr bench --json` child [`infr_json`](Self::infr_json) runs: this invocation's global
    /// flags, then the bench arguments matched to the llama.cpp arm.
    fn bench_command(&self, args: &[&str]) -> std::process::Command {
        let mut c = std::process::Command::new(&self.exe);
        c.args(&self.globals);
        c.arg("bench")
            .arg(&self.model)
            .args(["-r", &self.reps.to_string()]);
        c.args([
            "--ngl",
            &self.ngl.to_string(),
            "--dev",
            compare_infr_dev(&self.dev),
        ]);
        if self.threads > 0 {
            c.args(["-t", &self.threads.to_string()]);
        }
        if self.ubatch > 0 {
            c.args(["-u", &self.ubatch.to_string()]);
        }
        c.args(args).arg("--json");
        c
    }

    /// Run `infr bench` (this binary) and read its single-row [{"avg_ts":X}].
    fn infr(&self, args: &[&str]) -> anyhow::Result<f64> {
        self.infr_json(args)?[0]["avg_ts"]
            .as_f64()
            .context("infr bench: missing avg_ts")
    }

    /// Run `infr bench` and read the `mtp_ts` field `bench_mtp_tg`'s JSON output adds for
    /// MTP-capable models (issue #33, phase 4) — `args` should include `-n <N>` matching the
    /// baseline `infr` call this is compared against (the sweep's/compare's tg128 shape).
    fn infr_mtp(&self, args: &[&str]) -> anyhow::Result<f64> {
        self.infr_json(args)?[0]["mtp_ts"]
            .as_f64()
            .context("infr bench: missing mtp_ts (model has no MTP head, or -n was 0)")
    }

    /// Run `llama-bench -o json` and pick the row matching (n_prompt, n_gen): -pg adds extra rows.
    fn llama(&self, np: usize, ng: usize, args: &[&str]) -> Option<f64> {
        use std::process::Command;
        let mut c = Command::new(&self.llama_bench);
        c.args(&self.llama_model_args);
        c.args([
            "-ngl",
            &self.ngl.to_string(),
            "-dev",
            &self.dev,
            "-fa",
            "auto",
            "-r",
            &self.reps.to_string(),
            "-o",
            "json",
        ]);
        if self.threads > 0 {
            c.args(["-t", &self.threads.to_string()]);
        }
        if self.ubatch > 0 {
            c.args(["-ub", &self.ubatch.to_string()]);
        }
        c.args(args);
        let out = c.output().ok()?;
        let rows: serde_json::Value = match serde_json::from_slice(&out.stdout) {
            Ok(v) => v,
            Err(_) => {
                tracing::warn!(
                    "llama-bench failed (np={np} ng={ng}): {}",
                    String::from_utf8_lossy(&out.stderr).trim()
                );
                return None;
            }
        };
        rows.as_array()?.iter().find_map(|r| {
            let p = r["n_prompt"].as_u64()? as usize;
            let g = r["n_gen"].as_u64()? as usize;
            (p == np && g == ng).then(|| r["avg_ts"].as_f64())?
        })
    }

    /// The fixed prompt both tools' MTP arm decodes from — the SAME raw sentence
    /// [`bench_mtp_tg`] feeds infr's side, passed to llama-cli with `-no-cnv` so neither side
    /// chat-templates it. MTP throughput is dominated by the accept rate α, and α is strongly
    /// content-sensitive (greedy drafting collapses on some regimes) — the two engines are only
    /// comparable decoding the SAME un-templated content. The previous asymmetry (infr: raw fox
    /// sentence, α≈0.51 on the 9B; llama-cli: chat-templated "capital of France", a friendlier
    /// regime) manufactured ~0.05-0.08 of phantom ratio gap in the sweep's mtp128 row.
    const MTP_PROMPT: &str = MTP_SENTENCE;

    /// `llama-cli` sits alongside `llama-bench` in the same install (`/usr/sbin` on this box) —
    /// derive its path from `--llama-bench` instead of adding a second CLI flag: replace the
    /// binary name when `llama_bench` names it explicitly, else assume it's on `PATH` like the
    /// `llama-bench` default is.
    fn llama_cli_path(&self) -> String {
        if self.llama_bench.contains("llama-bench") {
            self.llama_bench.replace("llama-bench", "llama-cli")
        } else {
            "llama-cli".to_string()
        }
    }

    /// Shell `llama-cli` directly with MTP spec decode on (`llama-bench` has no spec-decode mode
    /// at all — issue #33's phase 4 context) and parse the LAST `Generation: X t/s` line from its
    /// combined stdout+stderr (robust to which stream a given llama.cpp build writes the perf
    /// summary to). `-r` reps average, matching every other measurement this tool prints.
    fn llama_cli_mtp(&self, n_gen: usize) -> Option<f64> {
        use std::process::Command;
        let cli = self.llama_cli_path();
        let gguf = self.gguf_path.to_string_lossy().into_owned();
        let n = n_gen.to_string();
        let mut samples = Vec::with_capacity(self.reps.max(1));
        for _ in 0..self.reps.max(1) {
            let out = Command::new(&cli)
                .args(["-m", &gguf])
                .args(["-ngl", "99"])
                .args(["-p", Self::MTP_PROMPT])
                .args(["-n", &n])
                .args(["--temp", "0", "--single-turn", "-no-cnv"])
                .args(["--spec-type", "draft-mtp", "--spec-draft-n-max", "6"])
                .output()
                .ok()?;
            let combined = format!(
                "{}\n{}",
                String::from_utf8_lossy(&out.stdout),
                String::from_utf8_lossy(&out.stderr)
            );
            match parse_llama_cli_gen_rate(&combined) {
                Some(v) => samples.push(v),
                None => {
                    tracing::warn!(
                        "llama-cli MTP run produced no parseable `Generation: X t/s` line: {}",
                        combined.trim()
                    );
                    return None;
                }
            }
        }
        Some(samples.iter().sum::<f64>() / samples.len().max(1) as f64)
    }

    /// infr's side of the DG compare arm (Phase 4/E): drives [`dg_bench_run`] — the SAME core
    /// `cmd_bench_diffusion_gemma` uses — in-process, at a fixed `-n <n_gen>` decode with a
    /// minimal 1-token prompt and no extra depth (this arm measures decode throughput only, not
    /// a coding-agent-shaped prefill scenario). `cpu` follows `ngl == 0`, matching every other
    /// arm's `-ngl 0` = CPU-reference-backend convention; Metal has no wiring here (`compare`
    /// doesn't expose a Metal device selector — out of scope for this arm).
    ///
    /// The one model run `compare` does in its own process, so it arms the exit report here
    /// under `prof.ops`, which `main` leaves unarmed for `compare` (see [`runs_a_model`]).
    fn dg_infr(&self, n_gen: usize) -> anyhow::Result<DgBenchResult> {
        if self.cfg.prof.ops {
            infr_prof_rt::arm_device_report();
        }
        dg_bench_run(
            &self.gguf_path,
            self.tok_path.as_deref(),
            1, // ignored — the shared natural prompt below defines the prefix
            n_gen,
            0,
            self.reps,
            // The SAME prompt the fork oracle decodes from (`Self::DG_PROMPT`) — entropy-bound
            // step counts are content-sensitive, so e2e is only comparable on shared content.
            Some(Self::DG_PROMPT),
            self.ngl == 0,
            false,
            &self.cfg,
        )
    }

    /// Fixed prompt for [`llama_diffusion`](Self::llama_diffusion)'s oracle run — arbitrary but
    /// fixed content, matching `Self::MTP_PROMPT`'s convention of one shared literal both sides
    /// decode from (entropy-bound step counts are content-sensitive, see `dg_bench_run`'s comment
    /// on why `infr`'s own dummy prompt is a fixed real sentence rather than raw ids).
    const DG_PROMPT: &str = "Write a short story about a robot learning to paint.";

    /// The reference fork's own build directories — `~/Projects/mxaddict/llama.cpp-dg`, the only
    /// place `arch=diffusion-gemma` support actually exists (it isn't merged into mainline
    /// llama.cpp): `build-vulkan` (GPU, `cmake -DGGML_VULKAN=ON`) or `build` (CPU-only). `cpu`
    /// picks between them, mirroring `-ngl 0` vs `-ngl >0` on every other arm. Used both as
    /// [`llama_diffusion_cli_path`](Self::llama_diffusion_cli_path)'s last-resort candidate AND as
    /// [`llama_diffusion`](Self::llama_diffusion)'s fallback target (see its doc comment).
    fn fork_diffusion_cli_path(cpu: bool) -> PathBuf {
        // `unwrap_or_default` keeps the shape of the old lookup — an unresolvable home yields a
        // path that simply does not exist, and every caller of this already probes for existence.
        // What changed is that Windows now resolves at all: `$HOME` is unset there.
        let fork = infr_plat::paths::home_dir()
            .unwrap_or_default()
            .join("Projects/mxaddict/llama.cpp-dg");
        let build = if cpu { "build" } else { "build-vulkan" };
        let bin = fork.join(build).join("bin");
        let cli = bin.join(Self::diffusion_cli_file());
        // Multi-config CMake generators put optimized binaries in a configuration directory.
        let release = bin.join("Release").join(Self::diffusion_cli_file());
        if cli.is_file() || !release.is_file() {
            cli
        } else {
            release
        }
    }

    /// `llama-diffusion-cli` as a file name on this platform. `Command::new` appends `.exe` on
    /// Windows by itself, but these lookups probe with `is_file()`, which does not.
    fn diffusion_cli_file() -> String {
        format!("llama-diffusion-cli{}", std::env::consts::EXE_SUFFIX)
    }

    /// Resolve `llama-diffusion-cli`'s binary path (Phase 4/E compare arm) — precedence, in order:
    ///   1. `INFR_LLAMA_DIFFUSION_CLI` env var (explicit override, e.g. a custom build location).
    ///   2. `llama-diffusion-cli` on `PATH` (a manual PATH walk — no extra `which` dependency for
    ///      one binary lookup).
    ///   3. [`fork_diffusion_cli_path`](Self::fork_diffusion_cli_path) — the reference fork's build.
    ///
    /// CAVEAT: mainline llama.cpp already ships a generic `llama-diffusion-cli` (LLaDA/Dream
    /// support), so tier 2 can resolve to a REAL binary that nonetheless doesn't know
    /// `arch=diffusion-gemma` (the fork's own unmerged addition) — it loads and errors "unknown
    /// model architecture" rather than failing to resolve at all, so this function alone can't
    /// detect the mismatch. [`llama_diffusion`](Self::llama_diffusion) is the one that actually
    /// runs the binary, so it catches that specific failure and falls through to tier 3 itself.
    fn llama_diffusion_cli_path(cpu: bool) -> PathBuf {
        if let Ok(p) = std::env::var("INFR_LLAMA_DIFFUSION_CLI") {
            return PathBuf::from(p);
        }
        if let Ok(path_var) = std::env::var("PATH") {
            for dir in std::env::split_paths(&path_var) {
                let cand = dir.join(Self::diffusion_cli_file());
                if cand.is_file() {
                    return cand;
                }
            }
        }
        Self::fork_diffusion_cli_path(cpu)
    }

    /// Shell `llama-diffusion-cli` (see [`llama_diffusion_cli_path`](Self::llama_diffusion_cli_path)
    /// for the resolution precedence) at a fixed `-n <n_gen>` decode and parse its own
    /// throughput/in-step-parallel/step-count numbers straight out of combined stdout+stderr (this
    /// binary has no `-o json` mode). `-ngl 999 -dev <dev>` for the GPU compare, `-ngl 0` for CPU —
    /// mirrors [`Self::llama`]'s handling.
    ///
    /// FALLBACK: if the resolved binary loads but rejects the model with "unknown model
    /// architecture" (the tier-2 PATH caveat documented on `llama_diffusion_cli_path` — a mainline
    /// install's generic diffusion CLI lacking this arch), retry against
    /// [`fork_diffusion_cli_path`](Self::fork_diffusion_cli_path) directly instead of reporting a
    /// hard failure. Detected once per call and then stuck to for the remaining reps.
    fn llama_diffusion(&self, n_gen: usize) -> Option<DgLlamaResult> {
        use std::process::Command;
        let cpu = self.ngl == 0;
        let mut cli = Self::llama_diffusion_cli_path(cpu);
        if !cli.is_file() {
            tracing::warn!(
                "llama-diffusion-cli not found ({}): set INFR_LLAMA_DIFFUSION_CLI, put it on PATH, \
                 or build the fork at ~/Projects/mxaddict/llama.cpp-dg (cmake -DGGML_VULKAN=ON \
                 -B build-vulkan && cmake --build build-vulkan --target llama-diffusion-cli)",
                cli.display()
            );
            return None;
        }
        let n = n_gen.to_string();
        let run = |cli: &Path| -> Option<String> {
            let mut c = Command::new(cli);
            c.args(&self.llama_model_args);
            c.args(["-p", Self::DG_PROMPT, "-n", &n]);
            if cpu {
                c.args(["-ngl", "0"]);
            } else {
                c.args(["-ngl", "999", "-dev", &self.dev]);
            }
            let out = c.output().ok()?;
            Some(format!(
                "{}\n{}",
                String::from_utf8_lossy(&out.stdout),
                String::from_utf8_lossy(&out.stderr)
            ))
        };
        let mut e2e = Vec::with_capacity(self.reps.max(1));
        let mut step = Vec::with_capacity(self.reps.max(1));
        let mut steps_v = Vec::with_capacity(self.reps.max(1));
        let mut fell_back = false;
        for _ in 0..self.reps.max(1) {
            let mut combined = run(&cli)?;
            if !fell_back && combined.contains("unknown model architecture") {
                let fork = Self::fork_diffusion_cli_path(cpu);
                tracing::warn!(
                    "{} doesn't support arch=diffusion-gemma (mainline install?) — falling back \
                     to the fork build at {}",
                    cli.display(),
                    fork.display()
                );
                cli = fork;
                fell_back = true;
                combined = run(&cli)?;
            }
            match parse_llama_diffusion_cli_output(&combined) {
                Some(r) => {
                    e2e.push(r.e2e_ts);
                    step.push(r.step_ts);
                    steps_v.push(r.steps);
                }
                None => {
                    tracing::warn!(
                        "llama-diffusion-cli produced no parseable throughput line: {}",
                        combined.trim()
                    );
                    return None;
                }
            }
        }
        let avg = |v: &[f64]| v.iter().sum::<f64>() / v.len().max(1) as f64;
        Some(DgLlamaResult {
            e2e_ts: avg(&e2e),
            step_ts: avg(&step),
            steps: avg(&steps_v),
        })
    }
}

/// llama.cpp's `llama-diffusion-cli` (the fork's DG oracle, Phase 4/E) prints its summary as two
/// plain-text lines (no `-o json` mode on this binary), e.g.:
///   `total time: 39559.95ms, time per step: 1582.40ms (25 steps over 1 blocks, entropy-bound)`
///   `throughput: 6.5 tok/s (256 tok in 39559.95ms), in-step parallel 162 tok/s (256-tok canvas x 25.0 steps/block)`
/// `e2e_ts` ("throughput:") and `step_ts` ("in-step parallel ... tok/s") both come off the SECOND
/// line; `steps` (total denoising steps run) comes off the FIRST line's "N steps over" — parsed
/// separately since it's the one number not repeated on the throughput line.
struct DgLlamaResult {
    e2e_ts: f64,
    step_ts: f64,
    steps: f64,
}

/// Pull a `float` out of `s` immediately after the first occurrence of `needle` (shared by
/// [`parse_llama_diffusion_cli_output`]'s two fields — same "walk forward from a fixed label"
/// approach as [`parse_llama_cli_gen_rate`], factored out here since this arm needs it twice).
fn parse_float_after(s: &str, needle: &str) -> Option<f64> {
    let idx = s.find(needle)?;
    let after = s[idx + needle.len()..].trim_start();
    let end = after
        .find(|c: char| !(c.is_ascii_digit() || c == '.'))
        .unwrap_or(after.len());
    after[..end].parse::<f64>().ok()
}

/// Whether `infr compare` / `infr compare --sweep` should run the MTP speculative-decode arm for a
/// model: requires both that MTP is enabled (`infr_llama::mtp::mtp_enabled()`) and that the model
/// carries an MTP (`nextn.*`) head.
fn should_compare_mtp(has_head: bool) -> bool {
    infr_llama::mtp::mtp_enabled() && has_head
}

/// Parse `llama-diffusion-cli`'s two-line summary — see [`DgLlamaResult`]'s doc comment for the
/// exact format. `steps` is scraped from " steps over " on the first line (walking BACKWARD to
/// the start of the number, the mirror image of [`parse_float_after`]'s forward walk, since the
/// number precedes the needle here); `e2e_ts`/`step_ts` come off the "throughput:"/"in-step
/// parallel " labels on the second line via `parse_float_after`.
fn parse_llama_diffusion_cli_output(output: &str) -> Option<DgLlamaResult> {
    let steps = {
        const NEEDLE: &str = " steps over ";
        let idx = output.find(NEEDLE)?;
        let before = &output[..idx];
        let start = before
            .char_indices()
            .rev()
            .find(|&(_, c)| !(c.is_ascii_digit() || c == '.'))
            .map_or(0, |(i, c)| i + c.len_utf8());
        before[start..].parse::<f64>().ok()?
    };
    let line = output.lines().find(|l| l.contains("in-step parallel"))?;
    let e2e_ts = parse_float_after(line, "throughput:")?;
    let step_ts = parse_float_after(line, "in-step parallel ")?;
    Some(DgLlamaResult {
        e2e_ts,
        step_ts,
        steps,
    })
}

/// diffusion-gemma's fixed decode length for the compare arm (Phase 4/E) — mirrors the oracle
/// invocation quoted in `docs/models/diffusion-gemma.md` (`-n 256`), so numbers seen here line up with
/// numbers already captured there.
const DG_N_GEN: usize = 256;

/// diffusion-gemma's compare arm (Phase 4/E, `docs/models/diffusion-gemma.md`): shared by
/// `cmd_compare`/`cmd_compare_sweep` at the point their old hard bail on `arch=diffusion-gemma`
/// used to sit (`ModelBench::new` no longer bails — see `is_dg`'s doc comment). Runs BOTH tools'
/// DG decode once at a fixed `-n 256` and returns the raw measurements; callers format their own
/// rows because `cmd_compare` prints a labeled table and `cmd_compare_sweep` needs `(model,
/// metric, infr, llama)` tuples for the ranked summary.
///
/// METRIC HONESTY: DG is entropy-bound — both implementations run a DIFFERENT NUMBER of denoise
/// steps for the same `-n 256` request (the early-stop point is content/implementation-sensitive:
/// see `dg_bench_run`'s comment on why the dummy prompt is a fixed real sentence, not raw ids), so
/// wall-clock end-to-end tok/s is NOT apples-to-apples between infr and llama.cpp — whichever tool
/// happens to trim its canvas earlier looks faster for free, independent of actual GPU work done.
/// The number that DOES reflect forward-pass work is per-step throughput
/// (`canvas_length * steps / decode_secs`): llama.cpp's own oracle already reports this as
/// "in-step parallel N tok/s", and infr's `dg_bench_run` computes the IDENTICAL formula
/// (`DgBenchResult::parallel_ts`), so `dg-step` is the metric this arm treats as the real
/// infr-vs-llama ratio (it's what feeds the sweep's "BIGGEST GAPS" ranking). `dg-e2e` is still
/// printed for visibility — informational only, each side's OWN step count folded into the row
/// text so the mismatch is visible instead of hidden.
fn dg_compare_measure(mb: &ModelBench) -> (anyhow::Result<DgBenchResult>, Option<DgLlamaResult>) {
    let infr = mb.dg_infr(DG_N_GEN);
    let llama = mb.llama_diffusion(DG_N_GEN);
    (infr, llama)
}

/// One `infr vs llama` cell of the comparison sweep: format both sides, print the table row, and
/// feed the ranked summary.
///
/// The row's LAYOUT is the point of this helper. The sweep's output is diffed against archived runs
/// (`docs/`-committed sweep tables), so the column widths and the three fallbacks —
/// `ERR` when infr's run failed, `NA` when llama-bench produced nothing, `-` for a ratio that has
/// no two finite numbers to divide — are a stable format, not a cosmetic choice. `cmd_compare_sweep`
/// wrote this block out twice (once for the four standard metrics, once for the `mtp128` column)
/// and the two copies could drift a space apart without any test noticing; they are one copy now.
///
/// Only rows where BOTH sides produced a positive number are pushed to `rows`: the summary ranks by
/// `infr/llama`, and a missing side has no ratio to rank. `err_ctx` is the caller's stderr prefix
/// for a failed infr run (the standard cells name the metric, the MTP cell does not) — it is
/// diagnostic text on stderr, deliberately NOT part of the archived table on stdout.
fn print_sweep_cell(
    short: &str,
    metric_label: &str,
    iv: anyhow::Result<f64>,
    lv: Option<f64>,
    err_ctx: &str,
    rows: &mut Vec<(String, String, f64, f64)>,
) {
    let is = iv.as_ref().map(|v| format!("{v:.0}")).unwrap_or_else(|e| {
        tracing::warn!("{err_ctx}: {e:#}");
        "ERR".into()
    });
    let ls = lv.map(|v| format!("{v:.0}")).unwrap_or_else(|| "NA".into());
    let ratio = match (iv.as_ref().ok(), lv) {
        (Some(&i), Some(l)) if l > 0.0 => {
            rows.push((short.to_string(), metric_label.to_string(), i, l));
            format!("{:.2}x", i / l)
        }
        _ => "-".into(),
    };
    // print-ok: program OUTPUT — an `infr compare` result table row; users pipe and diff it.
    println!("{short:<22} {metric_label:<10} | {is:>9} | {ls:>9} | {ratio:>10}");
}

/// `cmd_compare_sweep`'s DG rows: `dg-step` (in-step-parallel ratio — the real gap metric, feeds
/// `rows`/the ranked summary) and `dg-e2e` (informational, own-step-count e2e, NOT fed into
/// `rows`). See [`dg_compare_measure`]'s doc comment for why the split.
fn print_dg_sweep_rows(mb: &ModelBench, short: &str, rows: &mut Vec<(String, String, f64, f64)>) {
    let (infr, llama) = dg_compare_measure(mb);
    let step_label = "dg-step".to_string();
    let is = infr
        .as_ref()
        .map(|r| format!("{:.0}", r.parallel_ts))
        .unwrap_or_else(|e| {
            tracing::warn!("infr DG bench failed ({short}): {e:#}");
            "ERR".into()
        });
    let ls = llama
        .as_ref()
        .map(|r| format!("{:.0}", r.step_ts))
        .unwrap_or_else(|| "NA".into());
    let ratio = match (infr.as_ref().ok(), llama.as_ref()) {
        (Some(i), Some(l)) if l.step_ts > 0.0 => {
            rows.push((
                short.to_string(),
                step_label.clone(),
                i.parallel_ts,
                l.step_ts,
            ));
            format!("{:.2}x", i.parallel_ts / l.step_ts)
        }
        _ => "-".into(),
    };
    // print-ok: program OUTPUT — an `infr compare` result table row; users pipe and diff it.
    println!("{short:<22} {step_label:<10} | {is:>9} | {ls:>9} | {ratio:>10}");

    let e2e_label = "dg-e2e".to_string();
    match (&infr, &llama) {
        // print-ok: program OUTPUT — an `infr compare` result table row; users pipe and diff it.
        (Ok(i), Some(l)) => println!(
            "{short:<22} {e2e_label:<10} | {:>6.1}t/s@{:.0}st | {:>6.1}t/s@{:.0}st | informational (steps differ)",
            i.gen_ts, i.steps, l.e2e_ts, l.steps
        ),
        // print-ok: program OUTPUT — an `infr compare` result table row; users pipe and diff it.
        _ => println!(
            "{short:<22} {e2e_label:<10} | {:>9} | {:>9} | {:>10}",
            "-", "-", "-"
        ),
    }
}

/// Compare infr vs llama.cpp on coding-agent-shaped workloads. Shells out to `infr bench` (this same
/// binary) and `llama-bench` with matching flags, so both run the SAME model + GPU under one driver.
/// Scenarios (the target workload — see memory infr-optimization-priority):
///   • CONTEXT LOAD — cold prefill of a repo/file dump (pp at each ctx size)
///   • REPLY @depth — decode a `gen`-token reply with a session already in context (tg @ depth)
///   • SESSION TURN — ingest P then generate G at session depth (pg, the realistic per-turn unit)
#[allow(clippy::too_many_arguments)]
fn cmd_compare(
    model: &str,
    dev: &str,
    ngl: usize,
    threads: usize,
    reps: usize,
    ubatch: usize,
    ctx: &[usize],
    gen: usize,
    turns: &[String],
    llama_bench: &str,
    cfg: &Arc<Config>,
    globals: &[std::ffi::OsString],
) -> anyhow::Result<()> {
    let mb = ModelBench::new(
        model,
        dev,
        ngl,
        threads,
        reps,
        ubatch,
        llama_bench,
        cfg.clone(),
        globals,
    )?;
    let infr_b = |args: &[&str]| mb.infr(args);
    let llama_b = |np: usize, ng: usize, args: &[&str]| mb.llama(np, ng, args);

    let model_name = Path::new(model)
        .file_name()
        .and_then(|s| s.to_str())
        .unwrap_or(model);
    let ub_s = if ubatch > 0 {
        ubatch.to_string()
    } else {
        "tool-default".into()
    };
    // print-ok: program OUTPUT — an `infr compare` result table row; users pipe and diff it.
    println!("\nmodel: {model_name}   reps: {reps}   ubatch: {ub_s}");

    let row = |label: String, i: anyhow::Result<f64>, l: Option<f64>| {
        let is = i
            .as_ref()
            .map(|v| format!("{v:.0}"))
            .unwrap_or_else(|_| "ERR".into());
        let ls = l.map(|v| format!("{v:.0}")).unwrap_or_else(|| "NA".into());
        let ratio = match (i.as_ref().ok(), l) {
            (Some(&iv), Some(lv)) if lv > 0.0 => format!("{:.2}x", iv / lv),
            _ => "-".into(),
        };
        // print-ok: program OUTPUT — an `infr compare` result table row; users pipe and diff it.
        println!("{label:<17} | {is:>10} | {ls:>10} | {ratio:>8}");
    };
    let hdr = |title: &str| {
        // print-ok: program OUTPUT — an `infr compare` result table row; users pipe and diff it.
        println!(
            "\n{title:<17} | {:>10} | {:>10} | {:>8}",
            "infr", "llama.cpp", "infr/llama"
        );
        // print-ok: program OUTPUT — an `infr compare` result table row; users pipe and diff it.
        println!("{:-<18}+{:-<12}+{:-<12}+{:-<10}", "", "", "", "");
    };

    // diffusion-gemma (Phase 4/E): entirely different measurement shape (no upstream llama-bench
    // support for this arch — see `ModelBench::is_dg`'s doc comment), so it skips every AR
    // scenario below (CONTEXT LOAD / REPLY @depth / MTP / SHORT TURN / TURN all assume a
    // prefill-then-decode AR turn shape DG doesn't have) and returns after its own two rows.
    if mb.is_dg {
        hdr("DIFFUSION-GEMMA DECODE"); // entropy-bound block-diffusion decode, fixed -n 256
        let (infr, llama) = dg_compare_measure(&mb);
        let infr_steps = infr.as_ref().ok().map(|r| r.steps);
        let infr_e2e = infr.as_ref().ok().map(|r| r.gen_ts);
        row(
            "dg-step".to_string(),
            infr.map(|r| r.parallel_ts),
            llama.as_ref().map(|r| r.step_ts),
        );
        let fmt_st = |ts: Option<f64>, st: Option<f64>| match (ts, st) {
            (Some(t), Some(s)) => format!("{t:.1} t/s @ {s:.0} steps"),
            _ => "-".into(),
        };
        // print-ok: program OUTPUT — an `infr compare` result table row; users pipe and diff it.
        println!(
            "  dg-e2e (informational — step counts differ, not apples-to-apples): infr {}   llama {}",
            fmt_st(infr_e2e, infr_steps),
            fmt_st(llama.as_ref().map(|r| r.e2e_ts), llama.as_ref().map(|r| r.steps)),
        );
        return Ok(());
    }

    hdr("CONTEXT LOAD"); // cold prefill of a repo/file dump
    for &n in ctx {
        let np = n.to_string();
        row(
            format!("pp{n}"),
            infr_b(&["-p", &np, "-n", "0"]),
            llama_b(n, 0, &["-p", &np, "-n", "0"]),
        );
    }

    hdr("REPLY @depth"); // decode a reply with a session already in context
    let g = gen.to_string();
    for &d in ctx {
        let ds = d.to_string();
        row(
            format!("tg{gen}@{d}"),
            infr_b(&["-p", "0", "-n", &g, "-d", &ds]),
            llama_b(0, gen, &["-p", "0", "-n", &g, "-d", &ds]),
        );
    }

    // MTP DECODE (issue #33, phase 4 — perf-bottleneck visibility for the self-speculative decode
    // path, currently NET NEGATIVE at 36 t/s vs a ~100 t/s baseline): four numbers — infr/llama at
    // baseline tg, infr/llama with MTP on — plus each tool's own mtp/base speedup, so the gap AND
    // its shape (is infr's speculation slower to begin with, or is its baseline just slower) are
    // both visible in one section. Absent entirely when MTP is disabled
    // (`infr_llama::mtp::mtp_enabled()`) or for a GGUF with no `nextn.*` head.
    if should_compare_mtp(mb.has_mtp_head()) {
        hdr("MTP DECODE"); // self-speculative decode: baseline tg vs MTP-spec tg, both tools
        const N: usize = 128;
        let ns = N.to_string();
        let infr_base = infr_b(&["-p", "0", "-n", &ns]);
        let infr_mtp = mb.infr_mtp(&["-p", "0", "-n", &ns]);
        let llama_base = llama_b(0, N, &["-p", "0", "-n", &ns]);
        let llama_mtp = mb.llama_cli_mtp(N);
        // Each tool's own speedup (mtp/base) — NOT an infr-vs-llama ratio, so computed here rather
        // than through `row`'s ratio column (which is always infr/llama at one shape).
        let infr_speedup = match (infr_base.as_ref(), infr_mtp.as_ref()) {
            (Ok(&b), Ok(&m)) if b > 0.0 => Some(m / b),
            _ => None,
        };
        let llama_speedup = match (llama_base, llama_mtp) {
            (Some(b), Some(m)) if b > 0.0 => Some(m / b),
            _ => None,
        };
        row(format!("tg{N}"), infr_base, llama_base); // infr-vs-llama @ baseline
        row(format!("mtp{N}"), infr_mtp, llama_mtp); // infr-vs-llama @ MTP
        let fmt_x = |v: Option<f64>| v.map(|v| format!("{v:.2}x")).unwrap_or_else(|| "-".into());
        // print-ok: program OUTPUT — an `infr compare` result table row; users pipe and diff it.
        println!(
            "  own-tool speedup (mtp/base): infr {}   llama {}",
            fmt_x(infr_speedup),
            fmt_x(llama_speedup),
        );
    }

    // SHORT TURN — the tiny suffix prefill (m = 2..8 Linears): what a brief follow-up costs in a
    // warm multi-turn session (KV prefix reused, only the new tokens forward). This is the
    // multi-row-GEMV / spec-verify shape; 16 sits past the mrow gate (the first GEMM point) as
    // the cliff-edge reference. Cold (@0) isolates the kernels; @depth adds the attention term.
    hdr("SHORT TURN"); // tiny suffix prefill on a warm session
    for &n in &[2usize, 4, 8, 16] {
        let np = n.to_string();
        row(
            format!("pp{n}"),
            infr_b(&["-p", &np, "-n", "0"]),
            llama_b(n, 0, &["-p", &np, "-n", "0"]),
        );
        for &d in ctx {
            let ds = d.to_string();
            row(
                format!("pp{n}@{d}"),
                infr_b(&["-p", &np, "-n", "0", "-d", &ds]),
                llama_b(n, 0, &["-p", &np, "-n", "0", "-d", &ds]),
            );
        }
    }

    for t in turns {
        let (p, gg) = t.split_once(',').context("--turn expects `P,G`")?;
        let (pn, gn): (usize, usize) = (p.trim().parse()?, gg.trim().parse()?);
        hdr(&format!("TURN {t}")); // ingest P then generate G at session depth
        for &d in ctx {
            let ds = d.to_string();
            row(
                format!("pg{t}@{d}"),
                infr_b(&["--pg", t, "-d", &ds]),
                llama_b(pn, gn, &["-p", "0", "-n", "0", "-pg", t, "-d", &ds]),
            );
        }
    }
    Ok(())
}

/// Architecture-family recommended sampling `(temp, top_k, top_p)` — the published per-family
/// defaults (`top_k = 0` = keep-all, i.e. top_k disabled). infr enables `<think>` by default, so
/// the Qwen3.x row uses its THINKING recommendation. An unknown arch falls back to the neutral
/// chat default the whole engine used before this table existed.
fn arch_sampling(arch: &str) -> (f32, usize, f32) {
    use infr_llama::arch::*;
    match arch {
        // Qwen3.x thinking rec (Qwen team): temp 0.6 / top_k 20 / top_p 0.95.
        QWEN3 | QWEN3_MOE | QWEN35 | QWEN35_MOE => (0.6, 20, 0.95),
        // Qwen2/2.5 rec: a touch hotter, tighter nucleus.
        QWEN2 => (0.7, 20, 0.8),
        // Gemma (Google): higher temp, wide top_k.
        GEMMA3 | GEMMA4 | DIFFUSION_GEMMA => (1.0, 64, 0.95),
        // Meta Llama 3.x / 4 default generation_config: temp 0.6, top_p 0.9, top_k off.
        LLAMA | LLAMA4 => (0.6, 0, 0.9),
        // SmolLM3 (Hugging Face): the model card and generation_config recommend temp 0.6 /
        // top_p 0.95 and name no top_k, so top_k stays off as for Llama.
        SMOLLM3 => (0.6, 0, 0.95),
        // ERNIE 4.5 (Baidu): the checkpoint's generation_config.json sets temp 0.8 / top_p 0.8
        // and names no top_k; the 21B-A3B MoE GGUF declares the same in `general.sampling.*`.
        ERNIE4_5 | ERNIE4_5_MOE => (0.8, 0, 0.8),
        // DeepSeek: neutral chat default. The family publishes no per-arch recommendation, so all
        // four arch strings stay on the same neutral values rather than on invented ones; a file
        // that declares its own (`general.sampling.*`, or a `generation_config.json` sibling)
        // overrides them in `model_sampling_defaults`.
        DEEPSEEK | DEEPSEEK2 | DEEPSEEK32 | DEEPSEEK4 => (0.6, 20, 0.95),
        _ => (0.6, 20, 0.95),
    }
}

/// Per-field sampling override from the model's `generation_config.json` (the HF convention — the
/// model's OWN recommended generation params), found by [`generation_config_path`]. Present for
/// full-repo checkouts and for repos `infr pull` fetched it from; absent otherwise (then the
/// [`arch_sampling`] table drives). Each field is independent — a config that sets only
/// `temperature` overrides just that.
fn generation_config_sampling(gguf: &std::path::Path) -> (Option<f32>, Option<usize>, Option<f32>) {
    let Some(path) = generation_config_path(gguf) else {
        return (None, None, None);
    };
    let Ok(text) = std::fs::read_to_string(&path) else {
        return (None, None, None);
    };
    let Ok(v) = serde_json::from_str::<serde_json::Value>(&text) else {
        return (None, None, None);
    };
    (
        v.get("temperature")
            .and_then(|x| x.as_f64())
            .map(|x| x as f32),
        // A negative top_k is "keep all", as in the GGUF layer.
        v.get("top_k")
            .and_then(|x| x.as_i64())
            .map(|x| usize::try_from(x).unwrap_or(0)),
        v.get("top_p").and_then(|x| x.as_f64()).map(|x| x as f32),
    )
}

/// The `generation_config.json` that belongs to `gguf`: the one beside it (inside it, for a Hugging
/// Face model directory), else — for a GGUF inside a Hugging Face cache snapshot — the nearest one
/// between it and the snapshot root.
///
/// `infr pull` caches the file at the snapshot ROOT, the repo's own top level, while unsloth-style
/// repos keep their GGUFs a directory down (`snapshots/<commit>/UD-Q4_K_XL/<file>.gguf`), so
/// looking only beside the model never found it there. The walk stops at the snapshot root (the
/// directory directly inside `snapshots/`): above it is the cache, where nothing is this model's. A
/// GGUF outside any snapshot gets only the file beside it.
fn generation_config_path(gguf: &std::path::Path) -> Option<std::path::PathBuf> {
    const NAME: &str = "generation_config.json";
    // A Hugging Face model directory is its own snapshot: the file sits inside it.
    let dir = if gguf.is_dir() { gguf } else { gguf.parent()? };
    let root = dir
        .ancestors()
        .find(|a| a.parent().and_then(|p| p.file_name()) == Some("snapshots".as_ref()))
        .unwrap_or(dir);
    dir.ancestors()
        .take_while(|a| a.starts_with(root))
        .map(|a| a.join(NAME))
        .find(|p| p.is_file())
}

/// The model-aware sampling defaults for `gguf`: the [`arch_sampling`] family table, then any
/// [`generation_config_sampling`] sibling, then the file's own `general.sampling.*` keys
/// ([`infr_llama::arch::declared_sampling`]), each applied per field. The GGUF goes last because
/// it is the artifact actually being run: the converter seeds the keys from the checkout's
/// `generation_config.json`, but a `--metadata` override or a later edit can change them, and
/// llama.cpp reads only the GGUF. Returns `(temp, top_k, top_p, source_label)` — the label is for
/// the CLI banner so the effective sampler is never a mystery.
fn model_sampling_defaults(gguf: &std::path::Path) -> (f32, usize, f32, String) {
    let arch = infr_llama::arch::arch_of(gguf);
    let (mut t, mut k, mut p) = arch
        .as_deref()
        .map(arch_sampling)
        .unwrap_or((0.6, 20, 0.95));
    let mut src = arch.clone().unwrap_or_else(|| "default".to_string());
    for (layer, found) in [
        ("generation_config", generation_config_sampling(gguf)),
        ("gguf", infr_llama::arch::declared_sampling(gguf)),
    ] {
        let (next, contributed) = fold_sampling_layer(layer, (t, k, p), found);
        (t, k, p) = next;
        if contributed {
            src = format!("{src}+{layer}");
        }
    }
    (t, k, p, src)
}

/// One layer of [`model_sampling_defaults`] over `current`. A model file's recommendation is not
/// user input, so a temp or top-p outside the range the sampler accepts (`NaN`, `3.0`) is skipped
/// with a warning naming the layer, and the lower layer's value (ultimately the arch table's)
/// stays, rather than dropping the model to the library's greedy default. The flag says whether
/// the layer contributed any accepted value, for the banner's source label.
fn fold_sampling_layer(
    layer: &str,
    current: (f32, usize, f32),
    found: (Option<f32>, Option<usize>, Option<f32>),
) -> ((f32, usize, f32), bool) {
    let (mut t, mut k, mut p) = current;
    let mut contributed = false;
    let mut accept =
        |key: &str, value: f32, range: &std::ops::RangeInclusive<f32>, slot: &mut f32| {
            if range.contains(&value) {
                *slot = value;
                contributed = true;
            } else {
                tracing::warn!(
                    "ignoring the model's recommended {key} = {value} ({layer}): outside {} to {}",
                    range.start(),
                    range.end(),
                );
            }
        };
    if let Some(x) = found.0 {
        accept("sampling.temp", x, &TEMPERATURE_RANGE, &mut t);
    }
    if let Some(x) = found.2 {
        accept("sampling.top_p", x, &TOP_P_RANGE, &mut p);
    }
    if let Some(x) = found.1 {
        k = x;
        contributed = true;
    }
    ((t, k, p), contributed)
}

/// Fold the model's recommended sampling (see [`model_sampling_defaults`]) into the config the
/// models this command loads are handed, for the knobs no layer specified, and print a one-line
/// banner of the EFFECTIVE sampler. A `--temp`/`--top-k`/`--top-p` the user passed is already in
/// the resolved `cfg` (via `SamplingOpts::overrides`), so it wins and shows through here. Shared
/// by `run`, `serve` and `multi`.
///
/// The seam reads `sampling.*` off this returned `Config`, so what this function returns IS
/// what `infr run` samples with — the library default is greedy, which is right for goldens and
/// wrong for a chat REPL (pure argmax makes a thinking model degenerate).
///
/// **Precedence, unchanged:** the model recommendation is the LOWEST source, below the config file
/// and below the environment — so it may only fill a knob NO layer specified. "Did a
/// layer specify it?" used to be answered by re-publishing the resolved values into the process
/// environment and then probing `std::env::var(..).is_ok()`; now the `specified`
/// [`PartialConfig`] is threaded down from `main()` directly, and nothing writes `INFR_*` any
/// more.
///
/// A model recommendation outside the range the sampler accepts is skipped per layer in
/// [`model_sampling_defaults`]; a value the user gave (`--temp`, `INFR_TEMP`, the config file) is
/// range-checked by `Config::load` and is never replaced here.
fn apply_model_sampling_defaults(
    cfg: &Arc<Config>,
    specified: &PartialConfig,
    gguf: &std::path::Path,
) -> Arc<Config> {
    let (t, k, p, src) = model_sampling_defaults(gguf);
    let unapplied = infr_llama::arch::unapplied_sampling_keys(gguf);
    if !unapplied.is_empty() {
        tracing::warn!(
            "the model declares sampling settings infr does not apply: {}; only {} are honoured",
            unapplied.join(", "),
            infr_llama::arch::APPLIED_SAMPLING_KEYS.join(", "),
        );
    }
    let mut out = (**cfg).clone();
    if !specified.is_path_set("sampling.temp") {
        out.sampling.temp = t;
    }
    if !specified.is_path_set("sampling.top_k") {
        out.sampling.top_k = k;
    }
    if !specified.is_path_set("sampling.top_p") {
        out.sampling.top_p = p;
    }
    tracing::info!(
        "[sampling: temp={} top_k={} top_p={} ({src}); --temp/--top-k/--top-p to override]",
        out.sampling.temp,
        out.sampling.top_k,
        out.sampling.top_p,
    );
    Arc::new(out)
}

/// Decode `org/repo` from a Hugging Face Hub cache snapshot directory
/// (`.../models--<org>--<repo>/snapshots/<commit>`). Returns `None` for any other path.
fn hf_snapshot_repo_id(dir: &std::path::Path) -> Option<String> {
    let snapshots_dir = dir.parent()?;
    if snapshots_dir.file_name()?.to_str()? != "snapshots" {
        return None;
    }
    let repo_dir = snapshots_dir.parent()?.file_name()?.to_str()?;
    let encoded = repo_dir.strip_prefix("models--")?;
    if encoded.is_empty() {
        return None;
    }
    match encoded.split_once("--") {
        Some((org, repo)) if !org.is_empty() && !repo.is_empty() => Some(format!("{org}/{repo}")),
        Some(_) => None,
        None => Some(encoded.to_string()),
    }
}

/// Wire model identifier for `infr serve` and `infr multi`:
/// - GGUF file: the file's stem (e.g. `Qwen3-0.6B-Q4_K_M`), falling back to `"model"`.
/// - Hugging Face model directory (safetensors / EXL3): the `org/repo` id when invoked with a Hub
///   ref (`ModelRef::Repo`) or when `resolved` is a Hub cache snapshot
///   (`.../models--<org>--<repo>/snapshots/<commit>`); otherwise the directory's own `file_name()`
///   (canonicalising `.`/`..` when needed, and never calling `file_stem()`, which would strip
///   `.6B` off `Qwen3-0.6B`).
fn model_id_of(arg: &str, resolved: &std::path::Path) -> String {
    if !resolved.is_dir() {
        return resolved
            .file_stem()
            .and_then(|s| s.to_str())
            .filter(|s| !s.is_empty())
            .unwrap_or("model")
            .to_string();
    }
    if let Ok(infr_hub::ModelRef::Repo { repo, .. }) = infr_hub::ModelRef::parse(arg) {
        return repo;
    }
    if let Some(repo) = hf_snapshot_repo_id(resolved) {
        return repo;
    }
    let canon = if resolved.file_name().is_none() || !resolved.is_absolute() {
        std::fs::canonicalize(resolved).ok()
    } else {
        None
    };
    if let Some(repo) = canon.as_deref().and_then(hf_snapshot_repo_id) {
        return repo;
    }
    let effective = if resolved.file_name().is_none() {
        canon.as_deref().unwrap_or(resolved)
    } else {
        resolved
    };
    effective
        .file_name()
        .and_then(|s| s.to_str())
        .filter(|s| !s.is_empty())
        .unwrap_or("model")
        .to_string()
}

fn cmd_serve(
    model: &str,
    addr: &str,
    parallel: Option<usize>,
    cfg: &Arc<Config>,
    specified: &PartialConfig,
) -> anyhow::Result<()> {
    let (gguf, tok) = resolve(model, cfg)?;
    let model_id = model_id_of(model, &gguf);
    let sockaddr: std::net::SocketAddr = addr.parse().context("invalid --addr")?;
    // `--parallel` was EXPLICITLY set iff `Some`; the concurrent-path slot count defaults to 1, so
    // an unflagged `infr serve` hands one request the whole context window rather than a quarter of
    // it. Raising it is the user's call, and `--ctx` still pins the per-slot window either way.
    let parallel_explicit = parallel;
    let parallel = parallel.unwrap_or(1).max(1);

    // `--ctx` is the PER-SLOT context. `DeviceOpts::overrides` already validated it into
    // `device.ctx` (shared size grammar `8192`/`256k`/`50%`); the ParallelSeam below takes it from
    // the resolved config and divides it across the slots. One grammar, one meaning
    // (`infr_core::parse_size`, which is also what the `INFR_CTX` env layer parses).
    let is_dg = infr_llama::diffusion::is_diffusion_gemma(&gguf);
    let is_vulkan = !is_dg && matches!(selected_backend(cfg)?, Backend::Vulkan(_));

    let cfg = &apply_model_sampling_defaults(cfg, specified, &gguf);

    // ── the CONCURRENT path: dense/MoE/qwen35 on the Vulkan seam ────────────────────────────────
    // N KV slots off ONE weight upload, round-robin on the GPU at token granularity. This is the
    // default `infr serve` engine.
    if is_vulkan {
        let loaded = infr_llama::SeamModel::load_with(&gguf, tok.as_deref(), cfg.clone())?;
        // `--ctx` (or INFR_CTX) is the PER-SLOT window: an explicit token count is used verbatim,
        // a `%` is a fraction of the whole device's KV capacity split across the slots, and unset
        // derives it from the VRAM fit divided by N. See `SeamModel::vulkan_slot_ctx`.
        let want_ctx = cfg.device.ctx;
        let t0 = std::time::Instant::now();
        let engine = infr_llama::parallel::ParallelSeam::new(loaded, parallel, want_ctx)?;
        tracing::info!(
            "warmup: pipelines compiled in {:.1}s",
            t0.elapsed().as_secs_f32()
        );
        let n_slots = engine.n_slots();
        let max_ctx = engine.max_ctx();
        let generator: std::sync::Arc<dyn infr_server::ChatGenerator> = std::sync::Arc::new(
            ParallelGenerator::new(&gguf, tok.as_deref(), engine, cfg.clone())?,
        );
        let rt = tokio::runtime::Runtime::new()?;
        // print-ok: program OUTPUT — the serve/multi startup banner and routing listing.
        println!(
            "infr serve: {model_id} on http://{sockaddr}  (OpenAI /v1, {n_slots} slot{} x {max_ctx} ctx)",
            if n_slots == 1 { "" } else { "s" },
        );
        return rt.block_on(infr_server::serve(
            generator,
            model_id,
            sockaddr,
            n_slots,
            cfg.clone(),
        ));
    }

    // ── the SERIALISED path: CPU / Metal / diffusion-gemma ────────────────────────────
    // These have no multi-slot engine (one `&mut` ChatModel, one KV session), so concurrent
    // requests would only queue behind a Mutex. Warn ONLY when the user EXPLICITLY asked for
    // parallelism (`--parallel N>1`) — the default (unset) must stay silent, since every
    // CPU/Metal/diffusion serve would otherwise print a spurious "ignored" note.
    if matches!(parallel_explicit, Some(n) if n > 1) {
        tracing::warn!(
            "note: --parallel {} ignored on the CPU/Metal/diffusion backends (no multi-slot \
             engine); serving 1 request at a time. The Vulkan seam is the concurrent engine.",
            parallel_explicit.unwrap()
        );
    }

    // Seam-backed serve — the ONE engine: the SAME ChatModel + multi-slot session `infr run` uses
    // (built through the SAME `build_chat_model` funnel), so serve gets per-request suffix-only
    // prefill and cross-conversation prefix seeding for free. INFR_DEV=cpu / INFR_DEV=metal select
    // the reference backends; Vulkan is the default. qwen35 shares the SAME funnel as every other arch
    // (issue #30). Metal also honours INFR_SPEC_DRAFT (draft-verify speculative decode) via
    // `metal_chat_model` inside the funnel.
    let backend = match selected_backend(cfg)? {
        Backend::Vulkan(_) => "vulkan",
        Backend::Metal => "metal",
        Backend::Cpu => "cpu",
    };
    let mut m = build_chat_model(&gguf, tok.as_deref(), is_dg, cfg)?;
    {
        // Compile every lazily-built pipeline NOW (a tiny throwaway generation) so the first
        // request doesn't pay seconds of pipeline builds on top of its own prefill.
        let t0 = std::time::Instant::now();
        m.warmup()?;
        tracing::info!(
            "warmup: pipelines compiled in {:.1}s",
            t0.elapsed().as_secs_f32()
        );
        let generator: std::sync::Arc<dyn infr_server::ChatGenerator> = std::sync::Arc::new(
            SeamGenerator::new(&gguf, tok.as_deref(), m, backend, cfg.clone())?,
        );
        let rt = tokio::runtime::Runtime::new()?;
        // print-ok: program OUTPUT — the serve/multi startup banner and routing listing.
        println!("infr serve: {model_id} on http://{sockaddr}  (OpenAI /v1, agnostic seam)");
        rt.block_on(infr_server::serve(
            generator,
            model_id,
            sockaddr,
            1,
            cfg.clone(),
        ))
    }
}

/// Split a `MODEL[@VulkanN]` spec into (model_ref, Option<device_index>). The device suffix is the
/// text after the LAST `@` when it is `VulkanN` (case-insensitive) or bare digits; anything else is
/// treated as part of the model reference (so an `@` inside a path or HF ref is left alone). Returns
/// an error for an `@`-suffix that looks device-shaped but isn't a valid index.
fn parse_model_spec(spec: &str) -> anyhow::Result<(&str, Option<usize>)> {
    let Some(at) = spec.rfind('@') else {
        return Ok((spec, None));
    };
    let (head, tail) = (&spec[..at], &spec[at + 1..]);
    let lower = tail.to_ascii_lowercase();
    let digits = lower.strip_prefix("vulkan").unwrap_or(&lower);
    if !digits.is_empty() && digits.bytes().all(|b| b.is_ascii_digit()) {
        let idx: usize = digits
            .parse()
            .map_err(|_| anyhow!("invalid device suffix `@{tail}` in `{spec}`"))?;
        Ok((head, Some(idx)))
    } else {
        // Not a device suffix (e.g. an `@` inside the ref) — keep the whole thing as the model.
        Ok((spec, None))
    }
}

/// `infr multi` — host several models at once, each pinned to a physical GPU, on ONE OpenAI server
/// routed by model name. Data-parallel multi-device serving (Slice 1 of the multi-GPU campaign):
/// each model is a self-contained concurrent-slot [`infr_llama::parallel::ParallelSeam`] on its OWN backend/device
/// (`new_on`), so nothing crosses devices; the server dispatches a request to the generator for the
/// model it names. Graceful shutdown drains EVERY device (the server aborts all in-flight requests,
/// then each generator — and its backend — drops as `serve_multi` returns).
#[allow(clippy::too_many_arguments)]
fn cmd_multi(
    specs: &[String],
    addr: &str,
    parallel: usize,
    cfg: &Arc<Config>,
    specified: &PartialConfig,
) -> anyhow::Result<()> {
    let sockaddr: std::net::SocketAddr = addr.parse().context("invalid --addr")?;
    let parallel = parallel.max(1);

    // `infr multi` is the VULKAN concurrent engine only — the reference backends have no multi-slot
    // engine and no device pool to spread across. Refuse the reference-backend envs up front rather
    // than silently ignoring them.
    if !matches!(selected_backend(cfg)?, Backend::Vulkan(_)) {
        anyhow::bail!(
            "`infr multi` hosts models on the Vulkan device pool; drop INFR_DEV=cpu/INFR_DEV=metal \
             (the CPU/Metal reference backends have no multi-slot engine)"
        );
    }

    // The per-slot context for every hosted model, from `device.ctx` exactly as `serve` reads it:
    // `--ctx` (validated into that field by `cli_flag_layer`), else `INFR_CTX` or `[device] ctx`.
    let want_ctx = cfg.device.ctx;

    // Enumerate the device pool once: for validation, round-robin assignment of specs that omit a
    // device, and the routing table's device names.
    let devices = infr_vulkan::VulkanBackend::enumerate_devices(cfg).map_err(|e| anyhow!("{e}"))?;
    if devices.is_empty() {
        anyhow::bail!("no Vulkan physical devices found (see `infr devices`)");
    }

    // Load each model on its assigned device. Sequential on purpose: two concurrent multi-GiB weight
    // uploads to two devices would spike total memory; one at a time is the safe order (the iGPU
    // shares system RAM). Each `ParallelSeam::new_on` prints its own device selection + warmup line.
    let mut entries: Vec<(
        String,
        std::sync::Arc<dyn infr_server::ChatGenerator>,
        usize,
    )> = Vec::with_capacity(specs.len());
    let mut routing: Vec<(String, usize, String)> = Vec::with_capacity(specs.len());
    let mut used_ids: std::collections::HashSet<String> = std::collections::HashSet::new();

    for (i, spec) in specs.iter().enumerate() {
        let (model_ref, dev_opt) = parse_model_spec(spec)?;
        // Round-robin the pool for specs without an explicit device. Looked up by `index`, not by
        // position: a GPU that dropped out mid-process leaves a gap in the indices.
        let device = match dev_opt {
            Some(want) => devices.iter().find(|d| d.index == want).ok_or_else(|| {
                let listed: Vec<String> = devices
                    .iter()
                    .map(|d| format!("Vulkan{}", d.index))
                    .collect();
                anyhow!(
                    "`{spec}` asks for Vulkan{want}, which is not listed (listed: {}; see \
                     `infr devices`)",
                    listed.join(", ")
                )
            })?,
            None => &devices[i % devices.len()],
        };
        let dev = device.index;
        let (gguf, tok) = resolve(model_ref, cfg)?;
        if infr_llama::diffusion::is_diffusion_gemma(&gguf) {
            anyhow::bail!(
                "`{model_ref}` is a diffusion-gemma model, which `infr multi` does not host \
                 (no multi-slot engine); serve it on its own with `infr serve`"
            );
        }
        // Each hosted model resolves its own recommended sampling defaults over the shared base
        // `cfg` (user-specified overrides in `specified` still win for every model).
        let model_cfg = apply_model_sampling_defaults(cfg, specified, &gguf);

        // A stable, unique wire id, disambiguated by device when two specs collide (e.g. the same
        // model hosted twice on two GPUs — the demo).
        let stem = model_id_of(model_ref, &gguf);
        let mut model_id = stem.clone();
        if !used_ids.insert(model_id.clone()) {
            model_id = format!("{stem}@Vulkan{dev}");
            // Extremely unlikely second collision (same model, same device, twice): number it.
            let mut n = 2;
            while !used_ids.insert(model_id.clone()) {
                model_id = format!("{stem}@Vulkan{dev}#{n}");
                n += 1;
            }
        }

        tracing::info!(
            "[multi] loading {model_id} on Vulkan{dev} ({})",
            device.name
        );
        let loaded = infr_llama::SeamModel::load_with(&gguf, tok.as_deref(), model_cfg.clone())?;
        let engine =
            infr_llama::parallel::ParallelSeam::new_on(Some(dev), loaded, parallel, want_ctx)?;
        let n_slots = engine.n_slots();
        let dev_name = engine.device_name();
        let generator: std::sync::Arc<dyn infr_server::ChatGenerator> = std::sync::Arc::new(
            ParallelGenerator::new(&gguf, tok.as_deref(), engine, model_cfg)?,
        );
        routing.push((model_id.clone(), dev, dev_name));
        entries.push((model_id, generator, n_slots));
    }

    // Print the model → device routing so the demo shows exactly which model landed on which GPU.
    // print-ok: program OUTPUT — the serve/multi startup banner and routing listing.
    println!(
        "\ninfr multi: {} model(s) on http://{sockaddr}  (OpenAI /v1)",
        entries.len()
    );
    // print-ok: program OUTPUT — the serve/multi startup banner and routing listing.
    println!("  routing (model -> device):");
    for (id, dev, name) in &routing {
        // print-ok: program OUTPUT — the serve/multi startup banner and routing listing.
        println!("    {id}  ->  Vulkan{dev} ({name})");
    }
    // print-ok: program OUTPUT — the serve/multi startup banner and routing listing.
    println!();

    let rt = tokio::runtime::Runtime::new()?;
    rt.block_on(infr_server::serve_multi(entries, sockaddr, cfg.clone()))
}

#[cfg(test)]
mod tests {
    use super::*;
    use infr_llama::arch::*;

    /// A layer carrying a value the sampler would misread is skipped for that value: the lower
    /// layer's stays, and the layer does not count as a contributor.
    #[test]
    fn a_model_layer_outside_the_sampler_range_leaves_the_earlier_layer() {
        let arch = (0.6, 20, 0.95);
        for bad in [f32::NAN, f32::INFINITY, f32::NEG_INFINITY, -0.1, 3.0] {
            let (out, contributed) = fold_sampling_layer("gguf", arch, (Some(bad), None, None));
            assert_eq!(out, arch, "temp {bad}");
            assert!(!contributed, "temp {bad}");
        }
        for bad in [f32::NAN, f32::INFINITY, -0.1, 1.5] {
            let (out, contributed) = fold_sampling_layer("gguf", arch, (None, None, Some(bad)));
            assert_eq!(out, arch, "top_p {bad}");
            assert!(!contributed, "top_p {bad}");
        }
        // One bad value does not discard the layer's good ones.
        let (out, contributed) = fold_sampling_layer("gguf", arch, (Some(f32::NAN), Some(7), None));
        assert_eq!(out, (0.6, 7, 0.95));
        assert!(contributed);
        // In-range values, ends included, are applied.
        let (out, contributed) = fold_sampling_layer("gguf", arch, (Some(2.0), None, Some(0.0)));
        assert_eq!(out, (2.0, 20, 0.0));
        assert!(contributed);
    }

    /// A knob a layer specified is never touched by the model's recommendation, in range or not.
    #[test]
    fn a_specified_sampling_knob_ignores_the_model_recommendation() {
        let path = std::env::temp_dir().join("infr-no-such-model.gguf");
        let mut cfg = Config::default();
        cfg.sampling.temp = 0.3;
        cfg.sampling.top_p = 0.4;
        let specified = infr_core::config::cli::parse_reporting(&ConfigOverrides {
            sets: vec!["sampling.temp=0.3".into(), "sampling.top_p=0.4".into()],
            ..Default::default()
        })
        .expect("valid --set")
        .0;
        let out = apply_model_sampling_defaults(&Arc::new(cfg), &specified, &path);
        assert_eq!((out.sampling.temp, out.sampling.top_p), (0.3, 0.4));
    }

    /// The exit report is armed with `prof.ops` on, for the commands that can run a model here,
    /// and for no other, so an exported `INFR_PROF_OPS=1` does not make `infr pull` report that it
    /// timed nothing.
    #[test]
    fn only_commands_that_run_a_model_arm_the_device_report() {
        let mut on = Config::default();
        on.prof.ops = true;
        let off = Config::default();
        let arms = |cfg: &Config, argv: &[&str]| {
            let cli = Cli::try_parse_from(["infr"].iter().chain(argv)).expect("parses");
            wants_device_report(cfg, &cli.cmd.expect("a subcommand"))
        };
        for argv in [
            &["run", "m.gguf"][..],
            &["serve", "m.gguf"],
            &["multi", "a.gguf", "b.gguf"],
            &["bench", "m.gguf"],
            &["tune", "check", "m.gguf"],
        ] {
            assert!(arms(&on, argv), "{argv:?} runs a model");
            assert!(!arms(&off, argv), "{argv:?} with prof.ops off");
        }
        for argv in [
            &["pull", "m.gguf"][..],
            &["devices"],
            &["tune", "show"],
            &["tune", "list"],
            &["compare", "m.gguf"],
        ] {
            assert!(!arms(&on, argv), "{argv:?} runs no model in this process");
        }
    }

    /// A synthetic `INFR_*` environment, driven through the config env layer's INJECTED reader.
    ///
    /// This is what replaced the module's old `static ENV_LOCK: Mutex<()>`: the tests that used to
    /// mutate the real process environment — and therefore had to serialise
    /// against each other and restore afterwards — now build a `Config` from a `HashMap` and assert
    /// on the resolved value. Nothing here touches the process environment, so it all runs in
    /// parallel with everything else in the binary.
    fn env_layer(pairs: &[(&str, &str)]) -> PartialConfig {
        let map: std::collections::HashMap<String, String> = pairs
            .iter()
            .map(|(k, v)| ((*k).to_string(), (*v).to_string()))
            .collect();
        infr_core::config::env::parse(&|k| map.get(k).cloned())
            .expect("the env layer rejected a synthetic environment")
    }

    /// The layers a real invocation folds, minus the config file: `Default` < env < flags/`--set`.
    fn resolve_cfg(env: &[(&str, &str)], flags: PartialConfig, sets: &[&str]) -> Config {
        let cli = infr_core::config::ConfigLayer::cli(&ConfigOverrides {
            sets: sets.iter().map(|s| (*s).to_string()).collect(),
            flags,
            ..Default::default()
        })
        .expect("the cli layer rejected a valid override");
        Config::load_from_layers(&[env_layer(env), cli])
    }

    fn device_opts(dev: Option<&str>) -> DeviceOpts {
        DeviceOpts {
            dev: dev.map(str::to_string),
            ctx: None,
            ubatch: None,
            threads: None,
        }
    }

    #[test]
    fn tool_parsing_requires_nonempty_tools() {
        let empty = serde_json::json!([]);
        let tools = serde_json::json!([{"type": "function", "function": {"name": "bash"}}]);

        assert!(!tool_parsing_allowed(None, None));
        assert!(!tool_parsing_allowed(Some(&empty), None));
        assert!(tool_parsing_allowed(Some(&tools), None));
        assert!(!tool_parsing_allowed(Some(&tools), Some("none")));
    }

    /// A request's `min_p` and `logit_bias` reach the sequence's sampling scope; absent, they stay
    /// off.
    #[test]
    fn request_sampling_carries_min_p_and_logit_bias() {
        let p = infr_server::GenParams {
            min_p: Some(0.1),
            logit_bias: vec![(3, -100.0), (9, 2.0)],
            ..Default::default()
        };
        let s = request_sampling(&p);
        assert_eq!(s.min_p, Some(0.1));
        assert_eq!(s.logit_bias, [(3, -100.0), (9, 2.0)]);
        let s = request_sampling(&infr_server::GenParams::default());
        assert_eq!(s.min_p, None);
        assert!(!s.patches_logits());
    }

    /// `request_sampling` forwards `repeat_last_n` when set and keeps `RequestSampling::default`'s
    /// window (`64`) when absent; `repeat_last_n = 0` disables `repeat_penalty`.
    #[test]
    fn request_sampling_forwards_repeat_last_n_and_defaults_to_64() {
        let def = request_sampling(&infr_server::GenParams::default());
        assert_eq!(def.repeat_last_n, 64);

        let custom = request_sampling(&infr_server::GenParams {
            repeat_penalty: Some(1.2),
            repeat_last_n: Some(256),
            ..Default::default()
        });
        assert_eq!(custom.repeat_penalty, 1.2);
        assert_eq!(custom.repeat_last_n, 256);
        assert!(custom.penalties_active());

        let disabled = request_sampling(&infr_server::GenParams {
            repeat_penalty: Some(1.2),
            repeat_last_n: Some(0),
            ..Default::default()
        });
        assert_eq!(disabled.repeat_last_n, 0);
        assert!(!disabled.penalties_active());
    }

    /// A backend's refusal of a sampling field reaches the server as its `ParamError`, which it
    /// answers 400 naming the field; other errors are left alone.
    #[test]
    fn unsupported_sampling_becomes_a_param_error() {
        let e: anyhow::Error = infr_llama::sampling::UnsupportedSampling {
            param: "logit_bias",
            backend: "diffusion-gemma",
        }
        .into();
        let mapped = unsupported_sampling(&e).expect("mapped");
        let p = mapped
            .downcast_ref::<infr_server::ParamError>()
            .expect("a ParamError");
        assert_eq!(p.param, "logit_bias");
        assert_eq!(
            p.message,
            "logit_bias is not supported by the diffusion-gemma backend"
        );
        assert!(unsupported_sampling(&anyhow::anyhow!("boom")).is_none());
    }

    /// The forced-call parser accepts only a complete call. Every `None` here is now a failed
    /// request rather than a silent fall back to ordinary text, so a body cut short must never
    /// read as a call.
    #[test]
    fn forced_tool_call_needs_a_complete_named_call() {
        assert_eq!(
            forced_tool_call(r#"{"name": "get_weather", "arguments": {"city": "Oslo"}}"#),
            Some(("get_weather".into(), r#"{"city":"Oslo"}"#.into()))
        );
        assert_eq!(
            forced_tool_call("\n{\"name\": \"ls\"}\n</tool_call>"),
            Some(("ls".into(), "{}".into())),
            "a closing tag and absent arguments are both fine"
        );
        for bad in [
            r#"{"name": "get_weather", "argu"#, // cut short by max_tokens
            r#"{"arguments": {}}"#,
            r#"{"name": 7}"#,
            "",
        ] {
            assert_eq!(forced_tool_call(bad), None, "accepted {bad:?}");
        }
    }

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

    #[test]
    fn model_spec_parses_device_suffix() {
        assert_eq!(
            parse_model_spec("qwen.gguf@Vulkan1").unwrap(),
            ("qwen.gguf", Some(1))
        );
        assert_eq!(
            parse_model_spec("qwen.gguf@vulkan0").unwrap(),
            ("qwen.gguf", Some(0))
        );
        // Bare-digit suffix also accepted.
        assert_eq!(
            parse_model_spec("qwen.gguf@2").unwrap(),
            ("qwen.gguf", Some(2))
        );
        // No suffix.
        assert_eq!(parse_model_spec("qwen.gguf").unwrap(), ("qwen.gguf", None));
        // An `@` that isn't device-shaped (e.g. a revision) is left as part of the ref.
        assert_eq!(
            parse_model_spec("org/repo@main").unwrap(),
            ("org/repo@main", None)
        );
    }

    // ── finding 1: unified backend decision (resolve_backend / selected_backend) ────────────────

    /// Build a `BackendEnv` from an `INFR_DEV` value, for pure decision tests (no process env).
    fn env(dev: Option<&str>) -> BackendEnv {
        BackendEnv {
            dev: dev.map(str::to_string),
        }
    }

    #[test]
    fn dev_flag_beats_infr_dev_env() {
        // The `--dev` flag wins over INFR_DEV: `--dev metal` under `INFR_DEV=cpu` resolves to Metal.
        assert_eq!(
            resolve_backend(Some("metal"), env(Some("cpu"))).unwrap(),
            Backend::Metal
        );
        assert_eq!(
            resolve_backend(Some("cpu"), env(Some("Vulkan1"))).unwrap(),
            Backend::Cpu
        );
        // Case-insensitive; the original casing is preserved for the Vulkan spec.
        assert_eq!(
            resolve_backend(Some("Vulkan1"), BackendEnv::default()).unwrap(),
            Backend::Vulkan(Some("Vulkan1".to_string()))
        );
        // A bogus --dev is rejected.
        assert!(resolve_backend(Some("gpu9"), BackendEnv::default()).is_err());
    }

    #[test]
    fn infr_dev_env_parses_same_grammar_as_dev_flag() {
        // No flag: INFR_DEV drives the pick, same grammar as `--dev`.
        assert_eq!(
            resolve_backend(None, env(Some("Vulkan1"))).unwrap(),
            Backend::Vulkan(Some("Vulkan1".to_string()))
        );
        assert_eq!(
            resolve_backend(None, env(Some("cpu"))).unwrap(),
            Backend::Cpu
        );
        assert_eq!(
            resolve_backend(None, env(Some("metal"))).unwrap(),
            Backend::Metal
        );
        // Garbage INFR_DEV errors early with a clear message (typo protection).
        let e = resolve_backend(None, env(Some("foo"))).unwrap_err();
        let msg = format!("{e:#}");
        assert!(msg.contains("INFR_DEV"), "message names the source: {msg}");
        assert!(msg.contains("foo"), "message echoes the bad value: {msg}");
        // No env at all → the default, first discrete Vulkan GPU.
        assert_eq!(
            resolve_backend(None, BackendEnv::default()).unwrap(),
            Backend::Vulkan(None)
        );
    }

    #[test]
    fn compare_translates_llama_metal_device_for_infr() {
        assert_eq!(compare_infr_dev("MTL0"), "metal");
        assert_eq!(compare_infr_dev("mtl0"), "metal");
        assert_eq!(compare_infr_dev("Vulkan1"), "Vulkan1");
        assert_eq!(compare_infr_dev("metal"), "metal");
        assert_eq!(compare_infr_dev("cpu"), "cpu");
    }

    #[test]
    fn legacy_metal_cpu_flags_are_no_longer_read() {
        // The old INFR_METAL=1 / INFR_CPU=1 flags were removed cleanly — with no INFR_DEV set they
        // do NOT select a backend (they are not even config knobs: `manifest::NOT_KNOBS`), so the
        // resolver falls through to the Vulkan default.
        let cfg = resolve_cfg(
            &[("INFR_CPU", "1"), ("INFR_METAL", "1")],
            PartialConfig::default(),
            &[],
        );
        assert_eq!(cfg.device.dev, None);
        assert_eq!(selected_backend(&cfg).unwrap(), Backend::Vulkan(None));
    }

    #[test]
    fn dev_flag_lands_on_the_config_and_beats_an_inherited_infr_dev() {
        // Inherit INFR_DEV=cpu AND a stale INFR_CPU (a dead env), then pass `--dev vulkan0`: the
        // CLI layer beats the env layer in the fold, so `device.dev` is the flag's spec and the
        // reader agrees. That spec is what the deep Vulkan device pick has to see.
        let mut flags = PartialConfig::default();
        device_opts(Some("vulkan0")).overrides(&mut flags).unwrap();
        let cfg = resolve_cfg(&[("INFR_DEV", "cpu"), ("INFR_CPU", "1")], flags, &[]);
        assert_eq!(cfg.device.dev.as_deref(), Some("vulkan0"));
        assert_eq!(
            selected_backend(&cfg).unwrap(),
            Backend::Vulkan(Some("vulkan0".to_string()))
        );

        // `--dev metal` resolves to the `metal` spec (never to the removed INFR_METAL flag).
        let mut flags = PartialConfig::default();
        device_opts(Some("metal")).overrides(&mut flags).unwrap();
        let cfg = resolve_cfg(&[("INFR_DEV", "Vulkan1")], flags, &[]);
        assert_eq!(cfg.device.dev.as_deref(), Some("metal"));
        assert_eq!(selected_backend(&cfg).unwrap(), Backend::Metal);
    }

    #[test]
    fn unset_dev_flag_preserves_the_inherited_infr_dev() {
        // The other half of the precedence `DeviceOpts` has always documented: an UNSET `--dev`
        // specifies nothing, so whatever the environment (or the config file) said survives.
        let mut flags = PartialConfig::default();
        device_opts(None).overrides(&mut flags).unwrap();
        assert!(!flags.is_path_set("device.dev"));
        let cfg = resolve_cfg(&[("INFR_DEV", "Vulkan1")], flags, &[]);
        assert_eq!(cfg.device.dev.as_deref(), Some("Vulkan1"));
        assert_eq!(
            selected_backend(&cfg).unwrap(),
            Backend::Vulkan(Some("Vulkan1".to_string()))
        );
        // …and with neither, the default pick.
        let cfg = resolve_cfg(&[], PartialConfig::default(), &[]);
        assert_eq!(selected_backend(&cfg).unwrap(), Backend::Vulkan(None));
    }

    /// `infr multi` reads its per-slot context from `device.ctx`, as `serve` does: its own `--ctx`
    /// lands there (and wins over the environment), and without it `INFR_CTX` comes through.
    /// It used to parse `--ctx` privately, so `INFR_CTX` and `[device] ctx` never reached it.
    #[test]
    fn multi_ctx_reaches_the_config_like_serve() {
        let multi = |ctx: Option<&str>| Cmd::Multi {
            models: vec!["org/repo".into()],
            addr: "127.0.0.1:8080".into(),
            parallel: 1,
            ctx: ctx.map(str::to_string),
        };
        let flags = cli_flag_layer(&multi(Some("32k"))).unwrap();
        let cfg = resolve_cfg(&[("INFR_CTX", "16k")], flags, &[]);
        assert_eq!(cfg.device.ctx, Some(infr_core::SizeSpec::Bytes(32 * 1024)));

        let flags = cli_flag_layer(&multi(None)).unwrap();
        let cfg = resolve_cfg(&[("INFR_CTX", "16k")], flags, &[]);
        assert_eq!(cfg.device.ctx, Some(infr_core::SizeSpec::Bytes(16 * 1024)));

        assert!(
            cli_flag_layer(&multi(Some("lots"))).is_err(),
            "a bad --ctx fails fast"
        );
    }

    #[test]
    fn device_flags_land_on_the_config_layer() {
        let opts = DeviceOpts {
            dev: None,
            ctx: Some("32k".to_string()),
            ubatch: Some(512),
            threads: Some(6),
        };
        let mut flags = PartialConfig::default();
        opts.overrides(&mut flags).unwrap();
        let cfg = resolve_cfg(&[], flags, &[]);
        assert_eq!(cfg.device.ctx, Some(infr_core::SizeSpec::Bytes(32 * 1024)));
        assert_eq!(cfg.device.ubatch, Some(512));
        assert!(cfg.device.ubatch_specified, "-u pins the chunk height");
        assert_eq!(cfg.device.threads, Some(6));

        // `-u 0` keeps its "adaptive" meaning: carried verbatim, filtered by the seam (`v > 0`) —
        // but it is still SPECIFIED, which is what keeps the dense placement sweeps off.
        let mut flags = PartialConfig::default();
        DeviceOpts {
            dev: None,
            ctx: None,
            ubatch: Some(0),
            threads: None,
        }
        .overrides(&mut flags)
        .unwrap();
        let zero = resolve_cfg(&[], flags, &[]);
        assert_eq!(zero.device.ubatch, Some(0));
        assert!(
            zero.device.ubatch_specified,
            "`-u 0` must still count as a pin — the value is unusable, the intent is not"
        );

        // …and NO `-u` at all specifies neither half.
        let none = resolve_cfg(&[], PartialConfig::default(), &[]);
        assert_eq!(none.device.ubatch, None);
        assert!(!none.device.ubatch_specified);

        // A garbage `--ctx` still fails fast, with the same message.
        let e = DeviceOpts {
            dev: None,
            ctx: Some("banana".to_string()),
            ubatch: None,
            threads: None,
        }
        .overrides(&mut PartialConfig::default())
        .unwrap_err();
        assert!(format!("{e:#}").contains("invalid --ctx"), "{e:#}");
    }

    #[test]
    fn sampling_flags_land_on_the_config_layer_and_beat_the_env() {
        let opts = SamplingOpts {
            temp: Some(0.0),
            top_k: Some(40),
            top_p: Some(0.8),
            seed: Some(7),
            max_new: Some(64),
            no_think: false,
            think: false,
        };
        let mut flags = PartialConfig::default();
        opts.overrides(&mut flags);
        // An explicit `--temp 0` is NOT the same as an unspecified temp, even though 0.0 is also
        // the default: the layer records that it was ASKED for, which is what stops the
        // model-recommended default from filling it in.
        assert!(flags.is_path_set("sampling.temp"));
        let cfg = resolve_cfg(&[("INFR_TEMP", "0.6"), ("INFR_TOP_K", "20")], flags, &[]);
        assert_eq!(cfg.sampling.temp, 0.0);
        assert_eq!(cfg.sampling.top_k, 40);
        assert!((cfg.sampling.top_p - 0.8).abs() < 1e-6);
        assert_eq!(cfg.sampling.seed, Some(7));
        assert_eq!(cfg.sampling.max_new, 64);

        // `--no-think` / `--think` are the two INFR_NO_THINK polarities.
        let mut flags = PartialConfig::default();
        SamplingOpts {
            no_think: true,
            ..no_sampling_opts()
        }
        .overrides(&mut flags);
        assert!(resolve_cfg(&[], flags, &[]).sampling.no_think);
        let mut flags = PartialConfig::default();
        SamplingOpts {
            think: true,
            ..no_sampling_opts()
        }
        .overrides(&mut flags);
        assert!(
            !resolve_cfg(&[("INFR_NO_THINK", "1")], flags, &[])
                .sampling
                .no_think
        );
    }

    #[test]
    fn bench_pins_ignore_eos_through_the_cli_layer() {
        // What `cmd_bench`'s `set_var("INFR_IGNORE_EOS", "1")` used to do: a flag-level override,
        // so it wins over the environment exactly as that overwrite did.
        let layer = cli_flag_layer(&bench_cmd()).unwrap();
        assert!(layer.is_path_set("sampling.ignore_eos"));
        assert!(resolve_cfg(&[], layer, &[]).sampling.ignore_eos);
        // …and `run` does NOT pin it.
        let layer = cli_flag_layer(&Cmd::Run {
            model: "m".to_string(),
            message: None,
            diffusion_visual: String::new(),
            device: device_opts(None),
            sampling: no_sampling_opts(),
        })
        .unwrap();
        assert!(!layer.is_path_set("sampling.ignore_eos"));
    }

    #[test]
    fn set_reaches_a_knob_with_no_flag_and_loses_to_the_flag_that_has_one() {
        // `--set` is the escape hatch for the knobs with no dedicated flag…
        let cfg = resolve_cfg(
            &[],
            PartialConfig::default(),
            &["kernels.vulkan.tune.attn_flash.splits=2"],
        );
        let tune: Vec<(&str, &str)> = cfg
            .kernels
            .vulkan
            .tune
            .entries
            .iter()
            .map(|e| (e.key.as_str(), e.value.as_str()))
            .collect();
        assert_eq!(tune, [("attn_flash.splits", "2")]);
        // …it beats the environment…
        let cfg = resolve_cfg(
            &[("INFR_TEMP", "0.6")],
            PartialConfig::default(),
            &["sampling.temp=0.2"],
        );
        assert!((cfg.sampling.temp - 0.2).abs() < 1e-6);
        // …and it LOSES to the dedicated flag for the same field.
        let mut flags = PartialConfig::default();
        SamplingOpts {
            temp: Some(0.9),
            ..no_sampling_opts()
        }
        .overrides(&mut flags);
        let cfg = resolve_cfg(&[], flags, &["sampling.temp=0.2"]);
        assert!((cfg.sampling.temp - 0.9).abs() < 1e-6);
    }

    #[test]
    fn unknown_set_path_is_a_hard_error_with_a_suggestion() {
        let err = infr_core::config::ConfigLayer::cli(&ConfigOverrides {
            sets: vec!["nonsense.path=1".to_string()],
            ..Default::default()
        })
        .unwrap_err();
        let msg = format!("{err}");
        assert!(msg.contains("unknown config path"), "{msg}");
        assert!(msg.contains("nonsense.path"), "{msg}");

        // A near miss suggests the real path.
        let err = infr_core::config::ConfigLayer::cli(&ConfigOverrides {
            sets: vec!["kv.slot=2".to_string()],
            ..Default::default()
        })
        .unwrap_err();
        assert!(format!("{err}").contains("kv.slots"), "{err}");
    }

    /// A `bench` invocation with everything at its clap default — the shape `cli_flag_layer` sees.
    fn bench_cmd() -> Cmd {
        Cmd::Bench {
            model: "m".to_string(),
            n_prompt: 512,
            n_gen: 0,
            depth: 0,
            pg: None,
            reps: 3,
            ngl: 999,
            json: false,
            workload: None,
            device: device_opts(None),
        }
    }

    fn no_sampling_opts() -> SamplingOpts {
        SamplingOpts {
            temp: None,
            top_k: None,
            top_p: None,
            seed: None,
            max_new: None,
            no_think: false,
            think: false,
        }
    }

    // ── finding 3: local `.gguf` FILE vs HF ref classifier ──────────────────────────────────────
    #[test]
    fn is_local_gguf_requires_an_existing_gguf_file() {
        // Unique scratch dir (no tempfile dep); cleaned at the end.
        let dir = std::env::temp_dir().join(format!(
            "infr-cli-test-{}-{}",
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .unwrap()
                .as_nanos()
        ));
        std::fs::create_dir_all(&dir).unwrap();

        let gguf = dir.join("model.gguf");
        std::fs::write(&gguf, b"x").unwrap();
        assert!(is_local_gguf(&gguf), "an existing .gguf file is local");
        // Case-insensitive extension.
        let gguf_up = dir.join("model.GGUF");
        std::fs::write(&gguf_up, b"x").unwrap();
        assert!(is_local_gguf(&gguf_up));

        // A directory (even named `*.gguf`) is NOT local → falls through to the HF ref path.
        let dir_gguf = dir.join("weights.gguf");
        std::fs::create_dir_all(&dir_gguf).unwrap();
        assert!(!is_local_gguf(&dir_gguf));
        // A non-.gguf file is not local.
        let bin = dir.join("model.bin");
        std::fs::write(&bin, b"x").unwrap();
        assert!(!is_local_gguf(&bin));
        // A missing path is not local (a typo'd path → clearer error, not a network pull).
        assert!(!is_local_gguf(&dir.join("nope.gguf")));
        // An `org/repo` HF ref is obviously not a local file.
        assert!(!is_local_gguf(Path::new("qwen/Qwen3-8B")));

        std::fs::remove_dir_all(&dir).ok();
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

    #[test]
    fn arch_sampling_table_is_family_specific() {
        // Qwen3.x thinking rec; also the fallback for any unknown arch.
        assert_eq!(arch_sampling(QWEN3), (0.6, 20, 0.95));
        assert_eq!(arch_sampling(QWEN35_MOE), (0.6, 20, 0.95));
        assert_eq!(arch_sampling("some-future-arch"), (0.6, 20, 0.95));
        // Qwen2/2.5 runs hotter with a tighter nucleus.
        assert_eq!(arch_sampling(QWEN2), (0.7, 20, 0.8));
        // Gemma: high temp, wide top_k.
        assert_eq!(arch_sampling(GEMMA4), (1.0, 64, 0.95));
        // Llama: top_k off (0 = keep all), top_p 0.9.
        assert_eq!(arch_sampling(LLAMA), (0.6, 0, 0.9));
        // SmolLM3: Llama's top_k off, with its own top_p.
        assert_eq!(arch_sampling(SMOLLM3), (0.6, 0, 0.95));
        // ERNIE 4.5: its generation_config.json's temp and top_p, top_k off.
        assert_eq!(arch_sampling(ERNIE4_5), (0.8, 0, 0.8));
        assert_eq!(arch_sampling(ERNIE4_5_MOE), (0.8, 0, 0.8));
    }

    /// A `deepseek4` GGUF carrying `extra` metadata, written to `dir/model.gguf` (a directory of
    /// its own, so a `generation_config.json` sibling can sit beside it).
    fn sampling_fixture(dir: &std::path::Path, extra: Vec<(&str, infr_testkit::gguf::Meta)>) {
        use infr_testkit::gguf::{Meta, SyntheticModel};
        let mut meta = vec![(
            "general.architecture".to_string(),
            Meta::Str(DEEPSEEK4.into()),
        )];
        meta.extend(extra.into_iter().map(|(k, v)| (k.to_string(), v)));
        let model = SyntheticModel {
            meta,
            tensors: Vec::new(),
        };
        std::fs::write(dir.join("model.gguf"), model.to_gguf_bytes()).expect("write gguf");
    }

    fn sampling_dir(tag: &str) -> std::path::PathBuf {
        let dir =
            std::env::temp_dir().join(format!("infr-cli-sampling-{tag}-{}", std::process::id()));
        std::fs::create_dir_all(&dir).expect("temp dir");
        dir
    }

    /// The model layers override the family table field by field, in the order sidecar
    /// `generation_config.json`, then the GGUF's own `general.sampling.*` keys: the GGUF is what
    /// actually runs. The first case is the shape of the real DeepSeek-V4 file: temp and top_p
    /// declared, top_k left to the table.
    #[test]
    fn gguf_sampling_overrides_the_arch_table_and_the_sidecar() {
        use infr_testkit::gguf::Meta;
        let dir = sampling_dir("layers");
        let gguf = dir.join("model.gguf");
        let sidecar = dir.join("generation_config.json");
        let (table_t, table_k, table_p) = arch_sampling(DEEPSEEK4);

        sampling_fixture(&dir, Vec::new());
        let bare = model_sampling_defaults(&gguf);

        sampling_fixture(
            &dir,
            vec![
                ("general.sampling.temp", Meta::F32(1.0)),
                ("general.sampling.top_p", Meta::F32(1.0)),
            ],
        );
        let v4 = model_sampling_defaults(&gguf);

        // gguf-py writes top_k as an INT32, and llama.cpp reads a negative one as "keep all".
        sampling_fixture(&dir, vec![("general.sampling.top_k", Meta::I32(-1))]);
        let gguf_keep_all = model_sampling_defaults(&gguf).1;

        sampling_fixture(&dir, vec![("general.sampling.temp", Meta::F32(0.8))]);
        std::fs::write(&sidecar, r#"{"temperature": 0.3, "top_k": -1}"#).expect("write sidecar");
        let both = model_sampling_defaults(&gguf);

        std::fs::remove_file(&sidecar).expect("remove sidecar");
        std::fs::remove_file(&gguf).expect("remove gguf");
        std::fs::remove_dir(&dir).expect("remove temp dir");

        assert_eq!(bare, (table_t, table_k, table_p, DEEPSEEK4.to_string()));
        assert_eq!(v4, (1.0, table_k, 1.0, format!("{DEEPSEEK4}+gguf")));
        assert_eq!(gguf_keep_all, 0);
        assert_eq!(
            both,
            (0.8, 0, table_p, format!("{DEEPSEEK4}+generation_config+gguf")),
            "the GGUF's temp must win over the sidecar's, and the sidecar's top_k -1 means keep all"
        );
    }

    /// A bench harness whose `infr` is `exe`, for the compare tests below. No model is resolved:
    /// these exercise only how the child is spawned and how its outcome is read.
    fn bench_harness(exe: std::path::PathBuf, globals: Vec<std::ffi::OsString>) -> ModelBench {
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

    /// `infr pull` caches `generation_config.json` at the snapshot root, and an unsloth-style repo
    /// keeps its GGUF a directory below that: the walk finds it there, prefers one beside the GGUF,
    /// and never reaches past the snapshot root into the cache.
    #[test]
    fn generation_config_is_found_up_to_the_snapshot_root() {
        let base = sampling_dir("gencfg");
        let snap = base.join("models--org--repo/snapshots/c1");
        let gguf = snap.join("UD-Q4_K_XL/m.gguf");
        std::fs::create_dir_all(gguf.parent().unwrap()).expect("snapshot dirs");
        std::fs::write(&gguf, b"").expect("gguf");
        let write = |dir: &std::path::Path, t: f32| {
            std::fs::write(
                dir.join("generation_config.json"),
                format!(r#"{{"temperature": {t}}}"#),
            )
            .expect("write config")
        };

        // Above the snapshot root is the cache, not the model: never read.
        write(&base.join("models--org--repo"), 0.1);
        let above_root = generation_config_sampling(&gguf).0;
        write(&snap, 0.2);
        let at_root = generation_config_sampling(&gguf).0;
        write(gguf.parent().unwrap(), 0.3);
        let beside = generation_config_sampling(&gguf).0;

        // Outside any snapshot only the file beside the GGUF counts.
        let plain = base.join("plain/sub/m.gguf");
        std::fs::create_dir_all(plain.parent().unwrap()).expect("plain dirs");
        write(&base.join("plain"), 0.4);
        let plain_parent = generation_config_path(&plain);

        std::fs::remove_dir_all(&base).expect("remove temp dir");
        assert_eq!(above_root, None);
        assert_eq!(at_root, Some(0.2));
        assert_eq!(beside, Some(0.3));
        assert_eq!(plain_parent, None);
    }

    /// A Hugging Face model directory is a local model only with its `config.json`, resolves to
    /// itself with no tokenizer sidecar, and reads the `generation_config.json` inside it.
    #[test]
    fn a_model_directory_is_local_and_reads_its_own_generation_config() {
        let base = sampling_dir("hfdir");
        let model = base.join("models--org--repo/snapshots/c1");
        std::fs::create_dir_all(&model).expect("snapshot dir");
        let bare = is_local_hf_dir(&model);
        std::fs::write(model.join("config.json"), b"{}").expect("config");
        std::fs::write(model.join("tokenizer.json"), b"{}").expect("tokenizer");
        std::fs::write(
            model.join("generation_config.json"),
            br#"{"temperature": 0.6}"#,
        )
        .expect("generation config");
        let local = is_local_hf_dir(&model);
        let resolved = resolve(model.to_str().unwrap(), &Config::default()).expect("resolve");
        let temp = generation_config_sampling(&model).0;
        std::fs::remove_dir_all(&base).expect("remove temp dir");
        assert!(!bare, "a directory without config.json is not a model");
        assert!(local);
        assert_eq!(resolved, (model.clone(), None));
        assert_eq!(temp, Some(0.6));
    }

    /// A model directory resolves the same sampler as the GGUF llama.cpp's converter makes of it:
    /// the converter copies `generation_config.json` into `general.sampling.*`, and the directory
    /// load leaves those keys out because the CLI reads the file itself. Holds the pairs in
    /// `infr-llama`'s `hf_safetensors.rs` whose twins declare a sampler to that: the locally made
    /// Qwen2.5 twin, and LiquidAI's LFM3 upload.
    #[test]
    #[ignore = "needs the checkouts and their BF16 twins on disk (see hf_safetensors.rs)"]
    fn a_model_directory_samples_as_its_converted_gguf_declares() {
        let store = infr_hub::Store::discover().ok();
        let twins = infr_plat::paths::cache_dir().map(|d| d.join("twins"));
        // `(repo, twin, whether the twin declares top_p)`: LFM3's `generation_config.json` sets
        // no `top_p`, so its twin has none.
        let pairs = [
            (
                "Qwen/Qwen2.5-0.5B-Instruct",
                twins.map(|d| d.join("Qwen2.5-0.5B-Instruct-BF16.gguf")),
                true,
            ),
            (
                "LiquidAI/LFM3-1.7B",
                store.as_ref().and_then(|s| {
                    s.snapshot_file("LiquidAI/LFM3-1.7B-GGUF", "LFM3-1.7B-BF16.gguf")
                }),
                false,
            ),
        ];
        for (repo, twin, top_p) in pairs {
            let dir = store
                .as_ref()
                .and_then(|s| s.snapshot_file(repo, "model.safetensors"))
                .and_then(|p| p.parent().map(PathBuf::from));
            let (Some(dir), Some(twin)) = (dir, twin.filter(|p| p.is_file())) else {
                eprintln!("skip: the {repo} checkout or its twin is not on disk");
                continue;
            };
            let from_dir = generation_config_sampling(&dir);
            let declared = infr_llama::arch::declared_sampling(&twin);
            assert!(
                declared.0.is_some() && declared.1.is_some() && declared.2.is_some() == top_p,
                "{repo}: the twin declares a sampler: {declared:?}"
            );
            assert_eq!(from_dir, declared, "{repo}");
            let (dt, dk, dp, _) = model_sampling_defaults(&dir);
            let (gt, gk, gp, _) = model_sampling_defaults(&twin);
            assert_eq!((dt, dk, dp), (gt, gk, gp), "{repo}");
        }
    }

    /// The load-time warning names every `general.sampling.*` key infr does not apply, and nothing
    /// for a file that carries only the applied ones.
    #[test]
    fn unapplied_sampling_keys_are_the_ones_infr_ignores() {
        use infr_testkit::gguf::Meta;
        let dir = sampling_dir("unapplied");
        let gguf = dir.join("model.gguf");

        sampling_fixture(
            &dir,
            vec![
                ("general.sampling.temp", Meta::F32(1.0)),
                ("general.sampling.top_k", Meta::I32(40)),
                ("general.sampling.top_p", Meta::F32(0.9)),
            ],
        );
        let applied_only = infr_llama::arch::unapplied_sampling_keys(&gguf);

        sampling_fixture(
            &dir,
            vec![
                ("general.sampling.temp", Meta::F32(1.5)),
                ("general.sampling.penalty_repeat", Meta::F32(1.1)),
                ("general.sampling.min_p", Meta::F32(0.05)),
                ("general.name", Meta::Str("not a sampling key".into())),
            ],
        );
        let mixed = infr_llama::arch::unapplied_sampling_keys(&gguf);

        std::fs::remove_file(&gguf).expect("remove gguf");
        std::fs::remove_dir(&dir).expect("remove temp dir");

        assert!(applied_only.is_empty(), "{applied_only:?}");
        assert_eq!(
            mixed,
            ["general.sampling.min_p", "general.sampling.penalty_repeat"]
        );
    }

    /// `infr bench --json` must emit PARSEABLE JSON whose first key is `avg_ts`, in every
    /// combination of the optional MTP and placement blocks.
    ///
    /// This guards the exact failure that made `infr compare --sweep` print `ERR` for all 35 rows
    /// at 68a74b2 (backlog B6): `ModelBench::infr_json` runs `serde_json::from_slice` over the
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
        };
        for (name, line) in [
            ("bare", bench_json_line(&samples, "llama-bench", None, None)),
            (
                "placement",
                bench_json_line(&samples, "llama-bench", None, Some(&place)),
            ),
            (
                "mtp",
                bench_json_line(&samples, "llama-bench", Some(&mtp), None),
            ),
            (
                "both",
                bench_json_line(&samples, "llama-bench", Some(&mtp), Some(&place)),
            ),
        ] {
            assert!(
                line.starts_with("[{\"avg_ts\": "),
                "{name}: avg_ts must lead the object: {line}"
            );
            let v: serde_json::Value =
                serde_json::from_str(&line).unwrap_or_else(|e| panic!("{name}: {e}: {line}"));
            // Exactly what `ModelBench::infr_json` and `llama-bench -o json` readers do.
            assert_eq!(v[0]["avg_ts"].as_f64(), Some(110.0), "{name}");
            // The per-rep samples are carried, not just their mean (backlog B6: a single value
            // hides the one leg in thirteen that was 8.9% low).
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
            serde_json::from_str(&bench_json_line(&samples, label, None, None)).unwrap();
        assert_eq!(v[0]["workload"].as_str(), Some(label));
        // The placement block is what makes an archived number attributable after the fact.
        let v: serde_json::Value =
            serde_json::from_str(&bench_json_line(&samples, "text", Some(&mtp), Some(&place)))
                .unwrap();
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
            serde_json::from_str(&bench_json_line(&samples, "text", None, None)).unwrap();
        assert!(bare[0]["ubatch"].is_null());
        assert!(bare[0]["submit_cap"].is_null());
        // A Vulkan run of a DENSE model has a placement but no expert placement: those two keys
        // must be absent as well, so a reader cannot take a zeroed count for a measured one.
        let dense = infr_llama::BenchPlacement {
            experts_paged: 0,
            expert_layers: 0,
            ..place
        };
        let v: serde_json::Value =
            serde_json::from_str(&bench_json_line(&samples, "text", None, Some(&dense))).unwrap();
        assert_eq!(v[0]["ubatch"].as_u64(), Some(256));
        assert!(v[0]["experts_paged"].is_null());
        assert!(v[0]["expert_layers"].is_null());
    }

    /// `--workload` names one of three workloads and nothing else, and a file is read when the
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

    fn gen_stats(
        n_prompt: usize,
        n_cached: usize,
        n_gen: usize,
        ctx_full: bool,
    ) -> infr_llama::GenStats {
        infr_llama::GenStats {
            n_prompt,
            n_cached,
            n_gen,
            ctx_full,
            ..Default::default()
        }
    }

    /// B82: a reply the engine cut short because the context filled up is `length`, even though
    /// it generated fewer tokens than the request's budget. EOS before the budget is still `stop`,
    /// and a stop sequence wins over both.
    #[test]
    fn a_reply_cut_by_the_context_finishes_as_length() {
        use infr_server::Finish;
        assert_eq!(
            finish_reason(false, &gen_stats(4000, 0, 95, true), 2048),
            Finish::Length
        );
        assert_eq!(
            finish_reason(false, &gen_stats(10, 0, 95, false), 2048),
            Finish::Stop
        );
        assert_eq!(
            finish_reason(false, &gen_stats(10, 0, 2048, false), 2048),
            Finish::Length
        );
        assert_eq!(
            finish_reason(true, &gen_stats(4000, 0, 95, true), 2048),
            Finish::Stop
        );
        // EOS as the last allowed token: the model finished, it was not cut off.
        let eos_at_budget = infr_llama::GenStats {
            natural_stop: true,
            ..gen_stats(10, 0, 2048, false)
        };
        assert_eq!(finish_reason(false, &eos_at_budget, 2048), Finish::Stop);
    }

    /// B83: `prompt_tokens` is the whole prompt — the prefilled suffix plus the cached prefix — and
    /// the cached part is reported on its own.
    #[test]
    fn the_outcome_counts_the_whole_prompt() {
        let o = chat_outcome(infr_server::Finish::Stop, &gen_stats(1, 19_999, 7, false));
        assert_eq!(
            (o.prompt_tokens, o.cached_tokens, o.completion_tokens),
            (20_000, 19_999, 7)
        );
    }

    /// B86: the engine's context overflow reaches the server as its typed error (which it answers
    /// `400 context_length_exceeded`), also through added context; any other error is left alone.
    #[test]
    fn a_context_overflow_becomes_the_servers_typed_error() {
        let message = |input: &str, prompt, gen, client_set_max_tokens| {
            let overflow = anyhow::Error::new(infr_llama::ContextOverflow {
                prompt,
                gen,
                max_ctx: 4096,
            })
            .context("generating");
            context_length_exceeded(&overflow, input, client_set_max_tokens)
                .expect("an overflow must map")
                .downcast_ref::<infr_server::ContextLengthExceeded>()
                .expect("the server's type")
                .message
                .clone()
        };
        assert_eq!(
            message("messages", 5000, 0, true),
            "This model's maximum context length is 4095 tokens. However, your messages resulted \
             in 5000 tokens. Please reduce the length of the messages."
        );
        assert_eq!(
            message("messages", 3000, 2000, true),
            "This model's maximum context length is 4095 tokens. However, you requested 5000 \
             tokens (3000 in the messages, 2000 in the completion). Please reduce the length of \
             the messages or completion."
        );
        // A reply budget the client did not choose is not advice it can follow.
        assert!(message("messages", 3000, 2048, false)
            .ends_with("Please reduce the length of the messages."));
        // A request the size of the whole context is refused, and must not read as fitting.
        assert!(message("messages", 4096, 0, true)
            .contains("is 4095 tokens. However, your messages resulted in 4096"));
        // A raw completion's overflow names its prompt, in the same sentences.
        assert_eq!(
            message("prompt", 5000, 0, true),
            "This model's maximum context length is 4095 tokens. However, your prompt resulted \
             in 5000 tokens. Please reduce the length of the prompt."
        );
        assert_eq!(
            message("prompt", 3000, 2000, false),
            "This model's maximum context length is 4095 tokens. However, you requested 5000 \
             tokens (3000 in the prompt, 2000 in the completion). Please reduce the length of \
             the prompt."
        );
        assert!(context_length_exceeded(&anyhow::anyhow!("boom"), "messages", true).is_none());
    }

    /// Panics on its first generation, then generates normally; counts its KV resets.
    struct PanicOnceChat {
        calls: usize,
        resets: Arc<std::sync::atomic::AtomicUsize>,
    }

    impl infr_llama::chat::ChatModel for PanicOnceChat {
        fn render(&self, _messages: &[(&str, &str)]) -> anyhow::Result<String> {
            Ok(String::new())
        }

        fn generate(
            &mut self,
            _prompt: &str,
            _max_new: usize,
            _req: Option<&infr_llama::sampling::RequestCtx>,
            _on_piece: &mut dyn FnMut(&str),
        ) -> anyhow::Result<infr_llama::GenStats> {
            self.calls += 1;
            if self.calls == 1 {
                panic!("boom: generation panicked");
            }
            Ok(infr_llama::GenStats::default())
        }

        fn reset_kv(&mut self) {
            self.resets
                .fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        }
    }

    /// B84: one panicking generation must not take every later request down with it. The next
    /// lock recovers the model, drops its KV session once, and generation works again.
    #[test]
    fn a_panicked_generation_does_not_poison_the_served_model() {
        let resets = Arc::new(std::sync::atomic::AtomicUsize::new(0));
        let model: std::sync::Mutex<Box<dyn infr_llama::chat::ChatModel + Send>> =
            std::sync::Mutex::new(Box::new(PanicOnceChat {
                calls: 0,
                resets: resets.clone(),
            }));
        // The panic's message is expected in the captured output: no `set_hook` to hide it — it
        // is process-global and would also swallow another test's genuine failure.
        let first = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            let _ = lock_recovered(&model).generate("", 1, None, &mut |_| {});
        }));
        assert!(first.is_err(), "the first generation panics");
        for _ in 0..2 {
            assert!(lock_recovered(&model)
                .generate("", 1, None, &mut |_| {})
                .is_ok());
        }
        assert_eq!(
            resets.load(std::sync::atomic::Ordering::Relaxed),
            1,
            "the KV session is dropped once, after the panic, not on every request"
        );
    }

    // --- response_format: reply routing and request planning --------------------------------

    /// Feed `pieces` through a [`ConstrainedReply`]; returns its deltas and whether it fired calls.
    fn route_reply(calls_allowed: bool, pieces: &[&str]) -> (Vec<infr_engine::Delta>, bool) {
        let mut out = Vec::new();
        let mut reply = ConstrainedReply::new(
            calls_allowed.then(|| infr_engine::ToolSchemas::from_tools(&weather_tools())),
        );
        for p in pieces {
            reply.push(p, &mut |d| out.push(d));
        }
        let fired = reply.finish(&mut |d| out.push(d));
        (out, fired)
    }

    fn content_of(deltas: &[infr_engine::Delta]) -> String {
        deltas
            .iter()
            .filter_map(|d| match d {
                infr_engine::Delta::Content(t) => Some(t.as_str()),
                _ => None,
            })
            .collect()
    }

    /// A constrained JSON reply is content, streamed as it is decided — including text a
    /// reasoning splitter would misread — while a reply that took the grammar's call branch
    /// fires its calls, even with the opener split across pieces. A call block cut short is
    /// shown as content, as an unforced reply's would be.
    #[test]
    fn a_constrained_reply_is_content_or_calls() {
        let (d, fired) = route_reply(false, &["{\"a\": ", "\"<think>\"}"]);
        assert!(!fired);
        assert_eq!(d.len(), 2, "content must stream piece by piece: {d:?}");
        assert_eq!(content_of(&d), "{\"a\": \"<think>\"}");

        let (d, fired) = route_reply(true, &[" ", "{\"name\": \"x\"", "}"]);
        assert!(!fired);
        assert_eq!(content_of(&d), " {\"name\": \"x\"}");

        let (d, fired) = route_reply(
            true,
            &[
                "<tool",
                "_call>\n{\"name\": \"get_weather\", ",
                "\"arguments\": {\"city\": \"Oslo\"}}\n</tool_call>",
            ],
        );
        assert!(fired);
        assert_eq!(content_of(&d), "");
        match d.as_slice() {
            [infr_engine::Delta::ToolCall { name, arguments }] => {
                assert_eq!(name, "get_weather");
                assert_eq!(arguments, "{\"city\":\"Oslo\"}");
            }
            other => panic!("expected one call: {other:?}"),
        }

        let cut = "<tool_call>\n{\"name\": \"get_w";
        let (d, fired) = route_reply(true, &[cut]);
        assert!(!fired);
        assert_eq!(content_of(&d), cut);
    }

    /// A chat-template GGUF with no weights: a byte-level vocabulary plus Qwen's control and
    /// marker tokens, and a template that honours `enable_thinking` as Qwen3's does — enough for
    /// an [`infr_llama::chat::OaiRenderer`] and the grammar environment, with no model download.
    fn chat_only_gguf() -> infr_testkit::gguf::TempGguf {
        use infr_testkit::gguf::{Meta, SyntheticModel, TempGguf};
        // The byte-level alphabet: one token per byte, as GPT-2's BPE spells bytes.
        let mut bytes: Vec<String> = (0u8..=255)
            .map(|b| {
                let c = match b {
                    b'!'..=b'~' | 0xA1..=0xAC | 0xAE..=0xFF => char::from(b),
                    _ => char::from_u32(256 + u32::from(b)).expect("a char"),
                };
                c.to_string()
            })
            .collect();
        bytes.sort_unstable();
        bytes.dedup();
        let mut types = vec![1i32; bytes.len()];
        let mut tokens = bytes;
        for (t, ty) in [
            ("<|im_start|>", 3),
            ("<|im_end|>", 3),
            ("<think>", 4),
            ("</think>", 4),
            ("<tool_call>", 4),
            ("</tool_call>", 4),
        ] {
            tokens.push(t.to_string());
            types.push(ty);
        }
        let eos = tokens.iter().position(|t| t == "<|im_end|>").expect("eos") as u32;
        let template = "{% for m in messages %}{{ '<|im_start|>' + m.role + '\\n' + m.content + \
                        '<|im_end|>\\n' }}{% endfor %}{% if add_generation_prompt %}{{ \
                        '<|im_start|>assistant\\n' }}{% if enable_thinking is defined and \
                        enable_thinking is false %}{{ '<think>\\n\\n</think>\\n\\n' }}{% endif \
                        %}{% endif %}";
        let model = SyntheticModel {
            meta: vec![
                ("tokenizer.ggml.model".into(), Meta::Str("gpt2".into())),
                ("tokenizer.ggml.tokens".into(), Meta::StrArr(tokens)),
                ("tokenizer.ggml.token_type".into(), Meta::I32Arr(types)),
                ("tokenizer.ggml.merges".into(), Meta::StrArr(Vec::new())),
                ("tokenizer.ggml.eos_token_id".into(), Meta::U32(eos)),
                ("tokenizer.chat_template".into(), Meta::Str(template.into())),
            ],
            tensors: Vec::new(),
        };
        TempGguf::write("chat-only", &model)
    }

    /// A serve backend over [`chat_only_gguf`]'s renderer, with no model: `generate` records the
    /// prompt and replies with `reply`'s pieces. `renders` counts every reach for the renderer —
    /// the render, the constraint build and the token count all go through it.
    struct ScriptBackend {
        _gguf: infr_testkit::gguf::TempGguf,
        renderer: infr_llama::chat::OaiRenderer,
        watch: infr_llama::WeightWatch,
        constrains: bool,
        renders: std::sync::atomic::AtomicUsize,
        reply: Vec<&'static str>,
        /// What `generate` reports as `natural_stop`: whether the reply ended on EOS.
        natural_stop: bool,
        /// What `generate` reports as `grammar_stuck`.
        grammar_stuck: bool,
        prompts: std::sync::Mutex<Vec<String>>,
    }

    impl ScriptBackend {
        fn new(constrains: bool, reply: &[&'static str]) -> Self {
            let gguf = chat_only_gguf();
            Self {
                renderer: infr_llama::chat::OaiRenderer::open(
                    gguf.path(),
                    Arc::new(Config::default()),
                )
                .expect("renderer"),
                watch: infr_llama::WeightWatch::open_model(gguf.path()).expect("watch"),
                _gguf: gguf,
                constrains,
                renders: Default::default(),
                reply: reply.to_vec(),
                natural_stop: true,
                grammar_stuck: false,
                prompts: Default::default(),
            }
        }

        /// The same backend, reporting its reply as cut off (`natural_stop: false`).
        fn cut_off(mut self) -> Self {
            self.natural_stop = false;
            self
        }

        /// The same backend, reporting its grammar as stuck (`grammar_stuck: true`), which is no
        /// stop.
        fn stuck(mut self) -> Self {
            self.natural_stop = false;
            self.grammar_stuck = true;
            self
        }

        fn renders(&self) -> usize {
            self.renders.load(std::sync::atomic::Ordering::Relaxed)
        }
    }

    impl GenBackend for ScriptBackend {
        fn renderer(&self) -> &infr_llama::chat::OaiRenderer {
            self.renders
                .fetch_add(1, std::sync::atomic::Ordering::Relaxed);
            &self.renderer
        }
        fn weights(&self) -> &infr_llama::WeightWatch {
            &self.watch
        }
        fn max_new_default(&self) -> usize {
            64
        }
        fn request_ctx(
            &self,
            sampling: infr_llama::sampling::RequestSampling,
        ) -> infr_llama::sampling::RequestCtx {
            infr_llama::sampling::RequestCtx::new(sampling)
        }
        fn can_constrain(&self) -> bool {
            self.constrains
        }
        fn max_prompt_tokens(&self) -> Option<usize> {
            Some(4095)
        }
        fn generate(
            &self,
            prompt: &str,
            _max_new: usize,
            _constraint: Option<&mut infr_llama::grammar::Constraint>,
            _req: &infr_llama::sampling::RequestCtx,
            on_piece: &mut dyn FnMut(&str),
        ) -> anyhow::Result<infr_llama::GenStats> {
            self.prompts.lock().unwrap().push(prompt.to_string());
            for p in &self.reply {
                on_piece(p);
            }
            Ok(infr_llama::GenStats {
                n_gen: self.reply.len(),
                natural_stop: self.natural_stop,
                grammar_stuck: self.grammar_stuck,
                ..Default::default()
            })
        }
    }

    fn params_with(format: Option<infr_server::ResponseFormat>) -> infr_server::GenParams {
        infr_server::GenParams {
            response_format: format,
            ..Default::default()
        }
    }

    fn user_hi() -> [infr_engine::ChatMessage; 1] {
        [infr_engine::ChatMessage {
            role: "user".into(),
            content: "hi".into(),
            ..Default::default()
        }]
    }

    fn weather_tools() -> serde_json::Value {
        serde_json::json!([{"type": "function", "function": {
            "name": "get_weather",
            "parameters": {"type": "object", "properties": {"city": {"type": "string"}}}
        }}])
    }

    /// A forced tool call that did not complete is a `200` with `finish_reason: "length"` and no
    /// call, not a `500`: the budget ran out (`n_gen == max_new`, EOS not taken) or the request
    /// was cancelled after prefill. A reply that ended on EOS mid-call is the grammar's fault and
    /// stays an error.
    #[test]
    fn an_unfinished_forced_tool_call_finishes_as_length() {
        let tools = weather_tools();
        let cut: &[&'static str] = &[
            r#"{"name": "get_weather", "#,
            r#""arguments": "#,
            r#"{"city": "Os"#,
        ];
        let run = |be: &ScriptBackend, cancelled: bool| {
            let mut deltas = 0;
            let params = infr_server::GenParams {
                max_tokens: Some(cut.len() as u32),
                ..Default::default()
            };
            let out = run_chat(
                be,
                &user_hi(),
                Some(&tools),
                Some("required"),
                &params,
                &Arc::new(std::sync::atomic::AtomicBool::new(cancelled)),
                &mut |_| deltas += 1,
            );
            (out, deltas)
        };

        let (out, deltas) = run(&ScriptBackend::new(true, cut).cut_off(), false);
        let out = out.expect("a call cut by max_tokens is not an error");
        assert_eq!(out.finish, infr_server::Finish::Length);
        assert_eq!(deltas, 0, "no partial text or call goes out");

        let (out, deltas) = run(&ScriptBackend::new(true, cut), true);
        let out = out.expect("a cancelled call is not an error");
        assert_eq!(out.finish, infr_server::Finish::Length);
        assert_eq!(deltas, 0);

        let (out, deltas) = run(&ScriptBackend::new(true, cut), false);
        let err = out.expect_err("an EOS mid-call is the grammar's fault");
        assert!(err.to_string().contains("parseable"), "{err}");
        assert_eq!(deltas, 0);
    }

    /// A grammar that got stuck is never a normal stop, and never the client's fault: a schema
    /// that accepts nothing is refused when it compiles. Under a forced tool call and under
    /// `response_format` alike (with or without tokens out, with or without tools) it is a server
    /// error, not a `ParamError`, not `length` and not the "parseable call" error of an EOS
    /// mid-call. A reply cut by its budget stays `length`.
    #[test]
    fn a_stuck_grammar_is_a_server_error_never_a_400_or_a_stop() {
        let tools = weather_tools();
        let forced = |be: &ScriptBackend| {
            run_chat(
                be,
                &user_hi(),
                Some(&tools),
                Some("required"),
                &infr_server::GenParams::default(),
                &Arc::new(std::sync::atomic::AtomicBool::new(false)),
                &mut |_| {},
            )
        };
        let err = forced(&ScriptBackend::new(true, &[r#"{"name": "get_"#]).stuck())
            .expect_err("a stuck call grammar is an error");
        assert!(
            err.downcast_ref::<infr_server::ParamError>().is_none(),
            "{err}"
        );
        assert!(err.to_string().contains("allowed no token"), "{err}");

        let json = |be: &ScriptBackend, tools: Option<&serde_json::Value>| {
            let mut content = String::new();
            let out = run_chat(
                be,
                &user_hi(),
                tools,
                None,
                &params_with(Some(infr_server::ResponseFormat::JsonObject)),
                &Arc::new(std::sync::atomic::AtomicBool::new(false)),
                &mut |d| {
                    if let infr_engine::Delta::Content(t) = d {
                        content.push_str(&t)
                    }
                },
            );
            (out, content)
        };
        let stuck_json = [
            (
                "a stuck json_object request is a 500, not a 400: no tokens",
                ScriptBackend::new(true, &[]),
                None,
            ),
            (
                "json_object, mid-reply",
                ScriptBackend::new(true, &["{\"a\""]),
                None,
            ),
            (
                "with a tool-call branch",
                ScriptBackend::new(true, &[]),
                Some(&tools),
            ),
        ];
        for (what, be, offered) in stuck_json {
            let (out, _) = json(&be.stuck(), offered);
            let err = out.expect_err(what);
            assert!(
                err.downcast_ref::<infr_server::ParamError>().is_none(),
                "{what}: {err}"
            );
            assert!(
                err.to_string().contains("allowed no token"),
                "{what}: {err}"
            );
        }

        // A budget cut is `length`.
        let params = infr_server::GenParams {
            max_tokens: Some(1),
            ..params_with(Some(infr_server::ResponseFormat::JsonObject))
        };
        let out = run_chat(
            &ScriptBackend::new(true, &["{\"a\""]).cut_off(),
            &user_hi(),
            None,
            None,
            &params,
            &Arc::new(std::sync::atomic::AtomicBool::new(false)),
            &mut |_| {},
        )
        .expect("a budget cut is not an error");
        assert_eq!(out.finish, infr_server::Finish::Length);
    }

    /// A JSON reply with a `name` field is content while `get_weather` is the only tool offered,
    /// not a call to a tool named after the field; a call to `get_weather` still fires.
    #[test]
    fn a_json_answer_with_a_name_field_is_content_not_a_call() {
        let tools = weather_tools();
        let run = |reply: &[&'static str]| {
            let be = ScriptBackend::new(false, reply);
            let (mut content, mut calls) = (String::new(), Vec::new());
            let outcome = run_chat(
                &be,
                &user_hi(),
                Some(&tools),
                None,
                &params_with(None),
                &Arc::new(std::sync::atomic::AtomicBool::new(false)),
                &mut |d| match d {
                    infr_engine::Delta::Content(t) => content.push_str(&t),
                    infr_engine::Delta::ToolCall { name, .. } => calls.push(name),
                    _ => {}
                },
            )
            .expect("generate");
            (content, calls, outcome.finish)
        };
        let (content, calls, finish) = run(&["{\"name\": \"Alice\", ", "\"age\": 30}"]);
        assert_eq!(content, "{\"name\": \"Alice\", \"age\": 30}");
        assert!(calls.is_empty(), "{calls:?}");
        assert_eq!(finish, infr_server::Finish::Stop);

        let (content, calls, _) = run(&["{\"name\": \"get_weather\", ", "\"parameters\": {}}"]);
        assert_eq!(
            (content.as_str(), calls),
            ("", vec!["get_weather".to_string()])
        );
    }

    /// A `<think>` inside a tool call's arguments (a file being written that mentions the tag)
    /// stays in the call: one `ToolCall` with the text intact and no reasoning (the wire layer then
    /// answers `tool_calls`).
    #[test]
    fn a_think_inside_tool_arguments_fires_the_call() {
        let tools = serde_json::json!([{"type": "function", "function": {
            "name": "write_file",
            "parameters": {"type": "object", "properties": {"content": {"type": "string"}}}
        }}]);
        let be = ScriptBackend::new(
            false,
            &[
                "<tool_call>{\"name\":\"write_file\",\"arguments\":{\"content\":\"<th",
                "ink>x</think>\"}}</tool_call>",
            ],
        );
        let (mut reasoning, mut content, mut calls) = (String::new(), String::new(), Vec::new());
        run_chat(
            &be,
            &user_hi(),
            Some(&tools),
            None,
            &params_with(None),
            &Arc::new(std::sync::atomic::AtomicBool::new(false)),
            &mut |d| match d {
                infr_engine::Delta::Reasoning(t) => reasoning.push_str(&t),
                infr_engine::Delta::Content(t) => content.push_str(&t),
                infr_engine::Delta::ToolCall { name, arguments } => calls.push((name, arguments)),
                _ => {}
            },
        )
        .expect("generate");
        assert_eq!((reasoning.as_str(), content.as_str()), ("", ""));
        assert_eq!(
            calls,
            vec![(
                "write_file".to_string(),
                "{\"content\":\"<think>x</think>\"}".to_string()
            )]
        );
    }

    /// How `tools`, `tool_choice` and `response_format` combine (B137): a forced call wins and
    /// primes the call opener; with tools callable (`auto` or unset) the JSON grammar also admits
    /// calls, as OpenAI allows; `none` or no tools leaves JSON only. Every `response_format` plan
    /// renders with thinking off; free text keeps it. No model: a template-only GGUF.
    #[test]
    fn response_format_and_tools_combine_as_openai_does() {
        let be = ScriptBackend::new(true, &[]);
        let msgs = user_hi();
        let tools = weather_tools();
        let json = params_with(Some(infr_server::ResponseFormat::JsonObject));
        let plan = |tools: Option<&serde_json::Value>, choice: Option<&str>| {
            prepare(&be, &msgs, tools, choice, &json).expect("prepare")
        };
        const NO_THINK: &str = "<think>\n\n</think>\n\n";

        for forced in ["required", "get_weather"] {
            let p = plan(Some(&tools), Some(forced));
            assert!(matches!(p.plan, Plan::ForcedTool(_)), "{forced}");
            assert!(p.prompt.ends_with("<tool_call>\n"), "{forced}");
        }
        for choice in [None, Some("auto")] {
            let p = plan(Some(&tools), choice);
            assert!(
                matches!(p.plan, Plan::Json { calls: Some(_), .. }),
                "{choice:?}"
            );
            assert!(p.prompt.ends_with(NO_THINK), "{choice:?}: {:?}", p.prompt);
        }
        for (t, choice) in [(Some(&tools), Some("none")), (None, None)] {
            let p = plan(t, choice);
            assert!(
                matches!(p.plan, Plan::Json { calls: None, .. }),
                "{choice:?}"
            );
            assert!(p.prompt.ends_with(NO_THINK));
        }
        let free = prepare(&be, &msgs, Some(&tools), None, &params_with(None)).expect("prepare");
        assert!(matches!(&free.plan, Plan::Free { tools: Some(t) } if t.declares("get_weather")));
        assert!(
            !free.prompt.ends_with(NO_THINK),
            "thinking stays on: {:?}",
            free.prompt
        );

        // The count is the planned prompt's, against the backend's limit.
        let prepared = prepare_for_server(&be, &msgs, None, None, &json).expect("prepare");
        let want = be
            .renderer
            .count_tokens(&plan(None, None).prompt)
            .expect("tokenize");
        assert_eq!(prepared.prompt_tokens as usize, want);
        assert_eq!(prepared.context_length, Some(4095));
    }

    /// A request prepared for the server renders, builds its constraint and counts
    /// its tokens once; generating from that preparation reaches for the renderer no more, and
    /// generates the very prompt that was counted. Generation through the constrained reply path
    /// still yields the reply as content.
    #[test]
    fn a_prepared_request_is_rendered_once() {
        let be = ScriptBackend::new(true, &["{\"a\"", ": 1}"]);
        let msgs = user_hi();
        let json = params_with(Some(infr_server::ResponseFormat::JsonObject));
        let prepared = prepare_for_server(&be, &msgs, None, None, &json).expect("prepare");
        let after_prepare = be.renders();
        assert!(after_prepare > 0);
        let state: Prepared = prepared.into_state().expect("our own state");
        let counted_prompt = state.prompt.clone();
        let mut content = String::new();
        let outcome = run_prepared(
            &be,
            state,
            &json,
            &Arc::new(std::sync::atomic::AtomicBool::new(false)),
            &mut |d| {
                if let infr_engine::Delta::Content(t) = d {
                    content.push_str(&t);
                }
            },
        )
        .expect("generate");
        assert_eq!(be.renders(), after_prepare, "generation rendered again");
        assert_eq!(*be.prompts.lock().unwrap(), vec![counted_prompt]);
        assert_eq!(content, "{\"a\": 1}");
        assert_eq!(outcome.finish, infr_server::Finish::Stop);

        // Unprepared, `run_chat` prepares itself — once.
        let be = ScriptBackend::new(true, &["{}"]);
        run_chat(
            &be,
            &msgs,
            None,
            None,
            &json,
            &Arc::new(std::sync::atomic::AtomicBool::new(false)),
            &mut |_| {},
        )
        .expect("generate");
        let once = be.renders();
        let be2 = ScriptBackend::new(true, &[]);
        prepare(&be2, &msgs, None, None, &json).expect("prepare");
        assert_eq!(once, be2.renders(), "run_chat prepared more than once");
    }

    /// What cannot be honoured is a `400` naming the field at fault, before anything generates: a
    /// schema the grammar engine rejects (the tools' fault when a tool's schema is), a malformed
    /// tool, or a constraint on a backend that cannot apply one. A `oneOf` is no longer one of
    /// them.
    #[test]
    fn an_unenforceable_request_is_a_param_error_naming_its_field() {
        let be = ScriptBackend::new(true, &[]);
        let plain = ScriptBackend::new(false, &[]);
        let msgs = user_hi();
        let param_of = |r: anyhow::Result<Prepared>| -> (&'static str, String) {
            let e = r.err().expect("must be refused");
            let p = e
                .downcast_ref::<infr_server::ParamError>()
                .unwrap_or_else(|| panic!("untyped: {e:#}"));
            (p.param, p.message.clone())
        };
        let schema = |v| params_with(Some(infr_server::ResponseFormat::JsonSchema(v)));
        let bad = schema(serde_json::json!({"if": {}}));
        let (param, msg) = param_of(prepare(&be, &msgs, None, None, &bad));
        assert_eq!(param, "response_format");
        assert!(msg.contains("if"), "{msg}");

        let json = params_with(Some(infr_server::ResponseFormat::JsonObject));
        let bad_tool = serde_json::json!([{"type": "function", "function": {
            "name": "f", "parameters": {"if": {}}
        }}]);
        assert_eq!(
            param_of(prepare(&be, &msgs, Some(&bad_tool), None, &json)).0,
            "tools"
        );
        assert_eq!(
            param_of(prepare(
                &be,
                &msgs,
                Some(&bad_tool),
                Some("required"),
                &params_with(None)
            ))
            .0,
            "tools"
        );
        let nameless = serde_json::json!([{"type": "function", "function": {}}]);
        assert_eq!(
            param_of(prepare(&be, &msgs, Some(&nameless), None, &json)).0,
            "tools"
        );
        let one_of = serde_json::json!([{"type": "function", "function": {
            "name": "f", "parameters": {"oneOf": [
                {"type": "object", "properties": {"a": {"type": "string"}}},
                {"type": "object", "properties": {"b": {"type": "integer"}}}
            ]}
        }}]);
        assert!(
            prepare(&be, &msgs, Some(&one_of), None, &json).is_ok(),
            "oneOf in a tool"
        );

        assert_eq!(
            param_of(prepare(&plain, &msgs, None, None, &json)).0,
            "response_format"
        );
        let tools = serde_json::json!([{"type": "function", "function": {"name": "f"}}]);
        assert_eq!(
            param_of(prepare(
                &plain,
                &msgs,
                Some(&tools),
                Some("required"),
                &params_with(None)
            ))
            .0,
            "tool_choice"
        );
        // A backend that cannot constrain is refused before any grammar is compiled: the bad
        // tool schema is never reached.
        assert_eq!(
            param_of(prepare(
                &plain,
                &msgs,
                Some(&bad_tool),
                Some("required"),
                &params_with(None)
            ))
            .0,
            "tool_choice"
        );
        assert_eq!(
            param_of(prepare(&plain, &msgs, None, None, &bad)).0,
            "response_format"
        );
        // Free text needs no constraint, so the same backend serves it.
        assert!(prepare(&plain, &msgs, None, None, &params_with(None)).is_ok());
    }

    /// A model that keeps `ChatModel`'s default `generate_constrained` fails a
    /// constrained request with the typed `ConstraintUnsupported`, which serve answers as a `400`
    /// naming the field that asked for the grammar — not a `500`.
    #[test]
    fn an_unsupported_constraint_from_the_backend_is_a_param_error() {
        for (field, want) in [
            ("response_format", "response_format"),
            ("tool_choice", "tool_choice"),
        ] {
            let e: anyhow::Error = infr_llama::grammar::ConstraintUnsupported.into();
            let mapped = unsupported_constraint(&e, want).expect("typed");
            let p = mapped
                .downcast_ref::<infr_server::ParamError>()
                .expect("a ParamError");
            assert_eq!(p.param, want, "{field}");
        }
        assert!(unsupported_constraint(&anyhow::anyhow!("other"), "tools").is_none());
    }

    /// A model whose session opens after the generator is built: `limit` is what it reports once
    /// open, `0` before.
    struct LateSession(Arc<std::sync::atomic::AtomicUsize>);

    impl infr_llama::chat::ChatModel for LateSession {
        fn render(&self, _messages: &[(&str, &str)]) -> anyhow::Result<String> {
            Ok(String::new())
        }

        fn generate(
            &mut self,
            _prompt: &str,
            _max_new: usize,
            _req: Option<&infr_llama::sampling::RequestCtx>,
            _on_piece: &mut dyn FnMut(&str),
        ) -> anyhow::Result<infr_llama::GenStats> {
            Ok(Default::default())
        }

        fn max_prompt_tokens(&self) -> Option<usize> {
            match self.0.load(std::sync::atomic::Ordering::Relaxed) {
                0 => None,
                n => Some(n),
            }
        }
    }

    /// The serialised generator learns a session's size when a request is prepared, not only after
    /// a generation: a session opened after construction bounds the very next request, and a
    /// generation holding the model is never waited on.
    #[test]
    fn a_late_session_bounds_the_next_prepared_request() {
        let gguf = chat_only_gguf();
        let limit = Arc::new(std::sync::atomic::AtomicUsize::new(0));
        let generator = SeamGenerator {
            model: std::sync::Mutex::new(Box::new(LateSession(limit.clone()))),
            renderer: infr_llama::chat::OaiRenderer::open(gguf.path(), Arc::new(Config::default()))
                .expect("renderer"),
            watch: infr_llama::WeightWatch::open_model(gguf.path()).expect("watch"),
            backend: "cpu",
            vocab: 0,
            constrains: false,
            logprobs: false,
            max_prompt: 0.into(),
        };
        assert_eq!(GenBackend::max_prompt_tokens(&generator), None);
        limit.store(4095, std::sync::atomic::Ordering::Relaxed);
        assert_eq!(GenBackend::max_prompt_tokens(&generator), Some(4095));
        // While a generation holds the model, the last value read stands.
        let held = generator.model.lock().unwrap();
        limit.store(10, std::sync::atomic::Ordering::Relaxed);
        assert_eq!(GenBackend::max_prompt_tokens(&generator), Some(4095));
        drop(held);
    }

    /// A raw prompt that comes to no tokens (empty text, and a vocabulary that adds no BOS) is
    /// the request's typed fault naming `prompt`, refused before the engine sees it.
    #[test]
    fn an_empty_raw_prompt_is_a_param_error_naming_prompt() {
        let be = ScriptBackend::new(false, &["x"]);
        let cancel = Arc::new(std::sync::atomic::AtomicBool::new(false));
        let err = run_completion(&be, "", &params_with(None), &cancel, &mut |_| {}, None)
            .expect_err("an empty prompt must be refused");
        assert_eq!(
            err.downcast_ref::<infr_server::ParamError>(),
            Some(&infr_server::ParamError::empty_prompt())
        );
        assert!(be.prompts.lock().unwrap().is_empty(), "never generated");
        // Any text at all is generated from.
        run_completion(&be, "a", &params_with(None), &cancel, &mut |_| {}, None)
            .expect("generates");
    }

    // --- logprobs alignment -------------------------------------------------------------------

    /// A serve backend whose decode is scripted token by token, as the seam decode loop runs:
    /// each token's entry is queued on the request before its text, and the text arrives as the
    /// detokenizer releases it — nothing for a special token the stream skips, or for the first
    /// half of a character split across two tokens.
    struct TokenScript {
        be: ScriptBackend,
        /// `(id, the token's own bytes, the text the stream releases once it is decoded)`.
        tokens: Vec<(u32, &'static [u8], &'static str)>,
        hidden: Vec<u32>,
    }

    impl TokenScript {
        fn new(tokens: &[(u32, &'static [u8], &'static str)], hidden: &[u32]) -> Self {
            Self {
                be: ScriptBackend::new(false, &[]),
                tokens: tokens.to_vec(),
                hidden: hidden.to_vec(),
            }
        }
    }

    impl GenBackend for TokenScript {
        fn renderer(&self) -> &infr_llama::chat::OaiRenderer {
            self.be.renderer()
        }
        fn weights(&self) -> &infr_llama::WeightWatch {
            self.be.weights()
        }
        fn token_text(&self, id: u32) -> Option<(String, Vec<u8>)> {
            let (_, bytes, _) = self.tokens.iter().find(|t| t.0 == id)?;
            Some((String::from_utf8_lossy(bytes).into_owned(), bytes.to_vec()))
        }
        fn token_hidden(&self, id: u32) -> bool {
            self.hidden.contains(&id)
        }
        fn max_new_default(&self) -> usize {
            64
        }
        fn request_ctx(
            &self,
            sampling: infr_llama::sampling::RequestSampling,
        ) -> infr_llama::sampling::RequestCtx {
            infr_llama::sampling::RequestCtx::new(sampling)
        }
        fn can_constrain(&self) -> bool {
            false
        }
        fn max_prompt_tokens(&self) -> Option<usize> {
            Some(4095)
        }
        fn generate(
            &self,
            _prompt: &str,
            _max_new: usize,
            _constraint: Option<&mut infr_llama::grammar::Constraint>,
            req: &infr_llama::sampling::RequestCtx,
            on_piece: &mut dyn FnMut(&str),
        ) -> anyhow::Result<infr_llama::GenStats> {
            let mut n_gen = 0;
            for &(id, _, piece) in &self.tokens {
                n_gen += 1;
                req.push_logprob(infr_engine::TokenLogprob::unresolved(
                    id,
                    -(id as f32) / 100.0,
                    Vec::new(),
                ));
                if !piece.is_empty() {
                    on_piece(piece);
                }
                if req.aborted() {
                    return Ok(infr_llama::GenStats {
                        n_gen,
                        ..Default::default()
                    });
                }
            }
            Ok(infr_llama::GenStats {
                n_gen,
                natural_stop: true,
                ..Default::default()
            })
        }
    }

    fn logprob_params(stop: &[&str]) -> infr_server::GenParams {
        infr_server::GenParams {
            logprobs: true,
            stop: stop.iter().map(|s| s.to_string()).collect(),
            ..Default::default()
        }
    }

    /// One reply as a streaming client receives it: each text chunk with the entries the server
    /// puts on it (those emitted since the previous chunk), and the entries left for the finish
    /// chunk.
    type Chunks = (
        Vec<(String, Vec<infr_engine::TokenLogprob>)>,
        Vec<infr_engine::TokenLogprob>,
    );

    /// `/v1/completions` on `be`: entries arrive through `on_logprob` ahead of the text they ride.
    fn completion_chunks(be: &TokenScript, params: &infr_server::GenParams) -> Chunks {
        let pending = std::cell::RefCell::new(Vec::new());
        let mut chunks = Vec::new();
        run_completion(
            be,
            "a",
            params,
            &Arc::new(std::sync::atomic::AtomicBool::new(false)),
            &mut |text| chunks.push((text.to_owned(), pending.take())),
            Some(&mut |lp| pending.borrow_mut().push(lp)),
        )
        .expect("generate");
        (chunks, pending.take())
    }

    /// The chat route on `be`: entries arrive as `Delta::Logprob` ahead of the content they ride.
    /// Only content chunks are kept; an entry riding anything else fails the test.
    fn chat_chunks(be: &TokenScript, params: &infr_server::GenParams) -> Chunks {
        let mut pending = Vec::new();
        let mut chunks = Vec::new();
        run_chat(
            be,
            &user_hi(),
            None,
            None,
            params,
            &Arc::new(std::sync::atomic::AtomicBool::new(false)),
            &mut |d| match d {
                infr_engine::Delta::Logprob(lp) => pending.push(lp),
                infr_engine::Delta::Content(text) => {
                    chunks.push((text, std::mem::take(&mut pending)))
                }
                other => assert!(pending.is_empty(), "{pending:?} rode {other:?}"),
            },
        )
        .expect("generate");
        (chunks, pending)
    }

    fn ids(chunks: &Chunks) -> Vec<u32> {
        chunks
            .0
            .iter()
            .flat_map(|c| &c.1)
            .chain(&chunks.1)
            .map(|lp| lp.token)
            .collect()
    }

    fn text(chunks: &Chunks) -> String {
        chunks.0.iter().map(|c| c.0.as_str()).collect()
    }

    /// Every chunk's entries spell exactly its text, byte for byte, and none is left over.
    fn assert_aligned(route: &str, chunks: &Chunks) {
        for (text, lps) in &chunks.0 {
            let bytes: Vec<u8> = lps.iter().flat_map(|lp| lp.bytes.clone()).collect();
            assert_eq!(
                bytes,
                text.as_bytes(),
                "{route}: chunk {text:?} has {lps:?}"
            );
        }
        assert!(chunks.1.is_empty(), "{route}: left over {:?}", chunks.1);
    }

    /// A stop sequence spanning tokens: the reply ends before it, and so do the entries — the
    /// stop's own tokens, and the one after it, report nothing. Both routes.
    #[test]
    fn logprobs_stop_with_the_text_at_a_stop_sequence() {
        let be = TokenScript::new(
            &[
                (1, b"The", "The"),
                (2, b" cat", " cat"),
                (3, b"EN", "EN"),
                (4, b"D", "D"),
                (5, b" x", " x"),
            ],
            &[],
        );
        let params = logprob_params(&["END"]);
        for (route, chunks) in [
            ("completions", completion_chunks(&be, &params)),
            ("chat", chat_chunks(&be, &params)),
        ] {
            assert_eq!(text(&chunks), "The cat", "{route}");
            assert_eq!(ids(&chunks), [1, 2], "{route}");
            assert_aligned(route, &chunks);
        }
    }

    /// A stop sequence that starts inside a token: the token's head is returned, so its entry is
    /// too — the whole sampled token, as every entry is. Both routes.
    #[test]
    fn a_token_cut_by_a_stop_keeps_its_entry() {
        let be = TokenScript::new(
            &[
                (1, b"The", "The"),
                (2, b" ca", " ca"),
                (3, b"tEND", "tEND"),
                (4, b" x", " x"),
            ],
            &[],
        );
        let params = logprob_params(&["END"]);
        for (route, chunks) in [
            ("completions", completion_chunks(&be, &params)),
            ("chat", chat_chunks(&be, &params)),
        ] {
            assert_eq!(text(&chunks), "The cat", "{route}");
            assert_eq!(ids(&chunks), [1, 2, 3], "{route}");
            // The cut token's entry rides the chunk that ends with what it returned.
            let last = chunks.0.last().expect("a chunk");
            assert!(last.0.ends_with('t'), "{route}: {last:?}");
            assert_eq!(last.1.last().map(|lp| lp.text.as_str()), Some("tEND"));
            assert!(chunks.1.is_empty(), "{route}: left over {:?}", chunks.1);
        }
    }

    /// A special token the stream skips, in the middle of a reply, and a character split across
    /// two tokens: the special token has no text in the reply and reports nothing, and every
    /// entry after it still rides the chunk with its own text. Both routes.
    #[test]
    fn a_hidden_token_mid_reply_neither_stalls_nor_shifts_entries() {
        let be = TokenScript::new(
            &[
                (1, b"Hi", "Hi"),
                (2, b"<|im_start|>", ""),
                (3, b" there", " there"),
                (4, &[0xE4, 0xB8], ""),
                (5, &[0xAD], "\u{4E2D}"),
                (6, b"!", "!"),
            ],
            &[2],
        );
        let params = logprob_params(&[]);
        for (route, chunks) in [
            ("completions", completion_chunks(&be, &params)),
            ("chat", chat_chunks(&be, &params)),
        ] {
            assert_eq!(text(&chunks), "Hi there\u{4E2D}!", "{route}");
            assert_eq!(ids(&chunks), [1, 3, 4, 5, 6], "{route}");
            assert_aligned(route, &chunks);
        }
    }

    /// The renderer's hidden-token test reads the tokenizer's special flag: a control token is
    /// left out of streamed text, a marker the stream keeps is not, and neither is plain text.
    #[test]
    fn control_tokens_are_hidden_and_markers_are_not() {
        let be = ScriptBackend::new(false, &[]);
        let r = &be.renderer;
        let id = |t: &str| {
            (0..1024)
                .find(|&i| r.decode_ids(&[i]).is_ok_and(|d| d == t))
                .unwrap_or_else(|| panic!("no token {t:?}"))
        };
        assert!(r.token_is_hidden(id("<|im_start|>")));
        assert!(!r.token_is_hidden(id("<think>")));
        assert!(!r.token_is_hidden(id("a")));
    }

    // --- /v1/completions on a real model ----------------------------------------------------

    /// The served model these tests load when it is in the HF cache. With
    /// `INFR_TEST_REQUIRE_MODELS` set a missing file fails the test instead of skipping it: a
    /// skip passes, so a wrong cache path would otherwise report green without running anything.
    fn cached_qwen3_0_6b() -> Option<PathBuf> {
        cached_model("unsloth/Qwen3-0.6B-GGUF", "Qwen3-0.6B-Q4_K_M.gguf")
    }

    /// [`cached_qwen3_0_6b`] for Gemma 3 1B, whose chat template raises on messages whose roles do
    /// not alternate.
    fn cached_gemma3_1b() -> Option<PathBuf> {
        cached_model("unsloth/gemma-3-1b-it-GGUF", "gemma-3-1b-it-Q4_K_M.gguf")
    }

    fn cached_model(repo: &str, file: &str) -> Option<PathBuf> {
        let found = infr_hub::Store::discover()
            .ok()
            .and_then(|s| s.snapshot_file(repo, file));
        assert!(
            found.is_some() || std::env::var_os("INFR_TEST_REQUIRE_MODELS").is_none(),
            "{repo}/{file} is not in the HF cache, and INFR_TEST_REQUIRE_MODELS requires it"
        );
        if found.is_none() {
            eprintln!("skip: {repo}/{file} not in the HF cache");
        }
        found
    }

    /// `gguf` served on the CPU backend, one slot, on a free local port, once it accepts
    /// connections: the port and the server's task (abort it when done).
    async fn serve_on_cpu(
        gguf: &Path,
        cfg: &Arc<Config>,
    ) -> (u16, tokio::task::JoinHandle<anyhow::Result<()>>) {
        let served = build_chat_model(gguf, None, false, cfg).expect("load");
        let generator: Arc<dyn infr_server::ChatGenerator> = Arc::new(
            SeamGenerator::new(gguf, None, served, "cpu", cfg.clone()).expect("generator"),
        );
        let port = std::net::TcpListener::bind("127.0.0.1:0")
            .and_then(|l| l.local_addr())
            .expect("a free port")
            .port();
        let addr: std::net::SocketAddr = ([127, 0, 0, 1], port).into();
        let server = tokio::spawn(infr_server::serve(
            generator,
            "qwen3".into(),
            addr,
            1,
            cfg.clone(),
        ));
        let mut ready = false;
        for _ in 0..200 {
            if tokio::net::TcpStream::connect(addr).await.is_ok() {
                ready = true;
                break;
            }
            tokio::time::sleep(std::time::Duration::from_millis(25)).await;
        }
        assert!(ready, "the server never accepted a connection");
        (port, server)
    }

    /// One HTTP/1.1 request to `port`, read to the end; the status and the body.
    async fn http_post(port: u16, path: &str, body: &str) -> (u16, String) {
        use tokio::io::{AsyncReadExt, AsyncWriteExt};
        let mut conn = tokio::net::TcpStream::connect(("127.0.0.1", port))
            .await
            .expect("connect");
        let req = format!(
            "POST {path} HTTP/1.1\r\nHost: 127.0.0.1:{port}\r\nContent-Type: application/json\r\n\
             Content-Length: {}\r\nConnection: close\r\n\r\n{body}",
            body.len()
        );
        conn.write_all(req.as_bytes()).await.expect("write");
        let mut raw = String::new();
        conn.read_to_string(&mut raw).await.expect("read");
        let (head, body) = raw.split_once("\r\n\r\n").expect("an HTTP response");
        let status = head
            .split_whitespace()
            .nth(1)
            .and_then(|s| s.parse().ok())
            .expect("a status line");
        (status, body.to_string())
    }

    /// A chat template's `raise_exception` is the request's fault, not the server's: Gemma 3's
    /// template raises on roles that do not alternate, and the server answers `400`
    /// `invalid_request_error` naming `messages` with the template's own message, streamed or not.
    #[tokio::test(flavor = "multi_thread")]
    async fn a_template_raise_answers_400_on_a_real_model() {
        let Some(gguf) = cached_gemma3_1b() else {
            return;
        };
        let cfg = Arc::new(resolve_cfg(
            &[("INFR_DEV", "cpu"), ("INFR_CTX", "512")],
            PartialConfig::default(),
            &[],
        ));
        let (port, server) = serve_on_cpu(&gguf, &cfg).await;
        for stream in [false, true] {
            let body = serde_json::json!({
                "model": "gemma3",
                "messages": [
                    {"role": "user", "content": "hi"},
                    {"role": "user", "content": "hello again"},
                ],
                "max_tokens": 4,
                "stream": stream,
            })
            .to_string();
            let (status, out) = http_post(port, "/v1/chat/completions", &body).await;
            assert_eq!(status, 400, "stream={stream}: {out}");
            let v: serde_json::Value = serde_json::from_str(&out).expect("a JSON body");
            assert_eq!(v["error"]["type"], "invalid_request_error", "{out}");
            assert_eq!(v["error"]["param"], "messages", "{out}");
            assert!(
                v["error"]["message"]
                    .as_str()
                    .is_some_and(|m| m.contains("roles must alternate")),
                "{out}"
            );
        }
        server.abort();
    }

    /// `/v1/completions` served by the real serve adapter on the CPU reference backend continues a
    /// prompt exactly as the engine does when given the same prompt directly (greedy, so the two
    /// must agree token for token), counts the whole prompt and the reply in `usage`, and reports
    /// a reply cut by `max_tokens` as `length`.
    #[tokio::test(flavor = "multi_thread")]
    async fn completions_route_matches_the_engine_on_a_real_model() {
        let Some(gguf) = cached_qwen3_0_6b() else {
            return;
        };
        const MAX_TOKENS: usize = 8;
        let prompt = "The capital of France is";
        let cfg = Arc::new(resolve_cfg(
            &[("INFR_DEV", "cpu"), ("INFR_CTX", "512")],
            PartialConfig::default(),
            &[],
        ));
        let renderer = infr_llama::chat::OaiRenderer::open_with_tokenizer(&gguf, None, cfg.clone())
            .expect("renderer");
        let seen = renderer.with_bos(prompt);

        // The engine directly, on its own instance so no KV state is shared with the server's.
        let mut direct = build_chat_model(&gguf, None, false, &cfg).expect("load");
        let req = infr_llama::sampling::RequestCtx::new(infr_llama::sampling::RequestSampling {
            temp: Some(0.0),
            ..Default::default()
        });
        let mut expected = String::new();
        let stats = direct
            .generate(&seen, MAX_TOKENS, Some(&req), &mut |p| expected.push_str(p))
            .expect("direct generation");
        drop(direct);
        assert!(
            stats.n_gen == MAX_TOKENS && !stats.natural_stop,
            "the prompt must run to the budget for the `length` check: {stats:?}"
        );

        let (port, server) = serve_on_cpu(&gguf, &cfg).await;

        let body = serde_json::json!({
            "prompt": prompt,
            "max_tokens": MAX_TOKENS,
            "temperature": 0,
        })
        .to_string();
        let (status, out) = http_post(port, "/v1/completions", &body).await;
        server.abort();
        assert_eq!(status, 200, "{out}");
        let v: serde_json::Value = serde_json::from_str(&out).expect("a JSON body");
        assert_eq!(v["object"], "text_completion");
        assert_eq!(v["choices"][0]["text"], expected.as_str());
        assert_eq!(v["choices"][0]["finish_reason"], "length");
        let prompt_tokens = renderer.count_tokens(&seen).expect("count");
        assert_eq!(prompt_tokens, stats.n_prompt + stats.n_cached);
        assert_eq!(v["usage"]["prompt_tokens"], prompt_tokens);
        assert_eq!(v["usage"]["completion_tokens"], MAX_TOKENS);
        assert_eq!(v["usage"]["total_tokens"], prompt_tokens + MAX_TOKENS);
    }

    /// A reply cut off inside a multi-byte character returns its bytes as U+FFFD when it is not
    /// streamed, as llama.cpp's server does, and a streamed one drops them: Qwen3-0.6B on CPU, one
    /// greedy token forced by `logit_bias` to id 160, `ä` in the byte-level alphabet, the single
    /// byte `E4` that never completes.
    #[tokio::test(flavor = "multi_thread")]
    async fn a_reply_ending_mid_character_is_flushed_only_when_not_streamed_on_a_real_model() {
        let Some(gguf) = cached_qwen3_0_6b() else {
            return;
        };
        let cfg = Arc::new(resolve_cfg(
            &[("INFR_DEV", "cpu"), ("INFR_CTX", "512")],
            PartialConfig::default(),
            &[],
        ));
        let (port, server) = serve_on_cpu(&gguf, &cfg).await;
        let mut texts = Vec::new();
        for stream in [false, true] {
            let body = serde_json::json!({
                "prompt": "The capital of France is",
                "max_tokens": 1,
                "temperature": 0,
                "logit_bias": {"160": 100},
                "stream": stream,
            })
            .to_string();
            let (status, out) = http_post(port, "/v1/completions", &body).await;
            assert_eq!(status, 200, "stream={stream}: {out}");
            let text = if stream {
                // Every chunk's text, in order; a frame without one adds nothing.
                out.lines()
                    .filter_map(|l| l.strip_prefix("data: "))
                    .filter_map(|d| serde_json::from_str::<serde_json::Value>(d).ok())
                    .filter_map(|v| v["choices"][0]["text"].as_str().map(str::to_owned))
                    .collect::<String>()
            } else {
                let v: serde_json::Value = serde_json::from_str(&out).expect("a JSON body");
                assert_eq!(v["usage"]["completion_tokens"], 1, "{out}");
                v["choices"][0]["text"].as_str().expect("text").to_owned()
            };
            texts.push(text);
        }
        server.abort();
        assert_eq!(texts, ["\u{FFFD}", ""]);
    }

    /// A JSON answer with a `name` field is an answer on a real model, with tools offered: Qwen3-0.6B
    /// (CPU, greedy, thinking off through config, since the server has no per-request toggle) asked
    /// to reply with exactly `{"name": "Alice", "age": 30}` while `get_weather` is the only tool.
    /// The reply comes back as content, never as a call to a tool named `Alice`.
    #[tokio::test(flavor = "multi_thread")]
    async fn a_json_answer_with_a_name_field_is_content_on_a_real_model() {
        let Some(gguf) = cached_qwen3_0_6b() else {
            return;
        };
        let cfg = Arc::new(resolve_cfg(
            &[
                ("INFR_DEV", "cpu"),
                ("INFR_CTX", "512"),
                ("INFR_NO_THINK", "1"),
            ],
            PartialConfig::default(),
            &[],
        ));
        let (port, server) = serve_on_cpu(&gguf, &cfg).await;
        let body = serde_json::json!({
            "model": "qwen3",
            "messages": [{
                "role": "user",
                "content": "Reply with exactly this JSON and nothing else: {\"name\": \"Alice\", \"age\": 30}",
            }],
            "tools": weather_tools(),
            "temperature": 0,
            "max_tokens": 40,
        })
        .to_string();
        let (status, out) = http_post(port, "/v1/chat/completions", &body).await;
        server.abort();
        assert_eq!(status, 200, "{out}");
        let v: serde_json::Value = serde_json::from_str(&out).expect("a JSON body");
        let choice = &v["choices"][0];
        assert!(choice["message"]["tool_calls"].is_null(), "{out}");
        assert_eq!(choice["finish_reason"], "stop", "{out}");
        let content = choice["message"]["content"].as_str().expect("content");
        let answer: serde_json::Value = serde_json::from_str(content.trim())
            .unwrap_or_else(|e| panic!("the reply is not the JSON asked for ({e}): {content:?}"));
        assert_eq!(answer["name"], "Alice", "{content:?}");
    }

    /// A forced tool call cut by `max_tokens` is a `200` with `finish_reason: "length"` and no
    /// `tool_calls` on a real model, streamed or not, not a `500`: Qwen3-0.6B on CPU,
    /// `tool_choice: "required"`, four tokens, greedy.
    #[tokio::test(flavor = "multi_thread")]
    async fn a_forced_tool_call_cut_by_max_tokens_is_length_on_a_real_model() {
        let Some(gguf) = cached_qwen3_0_6b() else {
            return;
        };
        let cfg = Arc::new(resolve_cfg(
            &[("INFR_DEV", "cpu"), ("INFR_CTX", "512")],
            PartialConfig::default(),
            &[],
        ));
        let (port, server) = serve_on_cpu(&gguf, &cfg).await;
        for stream in [false, true] {
            let body = serde_json::json!({
                "model": "qwen3",
                "messages": [{"role": "user", "content": "What is the weather in Oslo?"}],
                "tools": weather_tools(),
                "tool_choice": "required",
                "temperature": 0,
                "max_tokens": 4,
                "stream": stream,
            })
            .to_string();
            let (status, out) = http_post(port, "/v1/chat/completions", &body).await;
            assert_eq!(status, 200, "stream={stream}: {out}");
            if stream {
                assert!(!out.contains("tool_calls"), "{out}");
                assert!(out.contains(r#""finish_reason":"length""#), "{out}");
                assert!(!out.contains("server_error"), "{out}");
            } else {
                let v: serde_json::Value = serde_json::from_str(&out).expect("a JSON body");
                let choice = &v["choices"][0];
                assert_eq!(choice["finish_reason"], "length", "{out}");
                assert!(choice["message"]["tool_calls"].is_null(), "{out}");
            }
        }
        server.abort();
    }

    /// `logprobs` on `/v1/completions`, served by the real serve adapter on the CPU backend, are the
    /// model's: the first reply token's entry equals the log-softmax of the engine's own logits row
    /// for that step (within [`LOGPROB_BOUND`]), the alternatives are that row's most likely
    /// tokens, and none of it moves with `temperature` — the numbers are taken before it. The
    /// entries' bytes spell the returned text, and `logprobs: 0` returns entries with no
    /// alternatives.
    #[tokio::test(flavor = "multi_thread")]
    async fn completions_logprobs_are_the_models_on_a_real_model() {
        /// How far a reported log probability may sit from the reference's: the report is a
        /// binary32 value with a binary64 normalizer, the reference a binary64 log-softmax of
        /// the same row.
        const LOGPROB_BOUND: f64 = 1e-5;
        const MAX_TOKENS: usize = 6;
        const TOP: usize = 5;
        let Some(gguf) = cached_qwen3_0_6b() else {
            return;
        };
        let prompt = "The capital of France is";
        let cfg = Arc::new(resolve_cfg(
            &[("INFR_DEV", "cpu"), ("INFR_CTX", "512")],
            PartialConfig::default(),
            &[],
        ));
        let renderer = infr_llama::chat::OaiRenderer::open_with_tokenizer(&gguf, None, cfg.clone())
            .expect("renderer");

        // The reference: the engine's logits row for the first reply token, on its own instance.
        let direct = build_chat_model(&gguf, None, false, &cfg).expect("load");
        let ids = direct
            .render_model()
            .encode(&renderer.with_bos(prompt))
            .expect("encode");
        let row = direct
            .render_model()
            .prefill_logits_cpu(&ids)
            .expect("logits");
        drop(direct);
        let max = row
            .iter()
            .fold(f64::NEG_INFINITY, |m, &l| m.max(f64::from(l)));
        let lse = max
            + row
                .iter()
                .map(|&l| (f64::from(l) - max).exp())
                .sum::<f64>()
                .ln();
        let reference = |id: u64| f64::from(row[id as usize]) - lse;
        let greedy = (0..row.len())
            .max_by(|&a, &b| row[a].total_cmp(&row[b]))
            .expect("a row") as u64;

        let (port, server) = serve_on_cpu(&gguf, &cfg).await;

        let complete = |body: serde_json::Value| async move {
            let (status, out) = http_post(port, "/v1/completions", &body.to_string()).await;
            assert_eq!(status, 200, "{body}: {out}");
            let v: serde_json::Value = serde_json::from_str(&out).expect("a JSON body");
            let text = v["choices"][0]["text"].as_str().expect("text").to_owned();
            let entries = v["choices"][0]["logprobs"]["content"]
                .as_array()
                .expect("logprobs.content")
                .clone();
            let finish = v["choices"][0]["finish_reason"]
                .as_str()
                .expect("finish_reason")
                .to_owned();
            (text, entries, finish)
        };
        let num = |e: &serde_json::Value| e["logprob"].as_f64().expect("a numeric logprob");
        // The entries cover the returned text byte for byte, one per generated token: all of
        // the budget unless the model ended the reply. Bytes rather than each token's text, since
        // a sampled character may be split across two tokens.
        let covers = |at: &str, text: &str, entries: &[serde_json::Value], finish: &str| {
            match finish {
                "length" => assert_eq!(entries.len(), MAX_TOKENS, "{at}"),
                "stop" => assert!((1..=MAX_TOKENS).contains(&entries.len()), "{at}"),
                other => panic!("{at}: finish_reason {other}"),
            }
            let bytes: Vec<u8> = entries
                .iter()
                .flat_map(|e| e["bytes"].as_array().expect("bytes").clone())
                .map(|b| b.as_u64().expect("a byte") as u8)
                .collect();
            assert_eq!(bytes, text.as_bytes(), "{at}");
        };

        let mut first: Option<serde_json::Value> = None;
        for temperature in [0.0, 0.1, 1.5] {
            let (text, entries, finish) = complete(serde_json::json!({
                "prompt": prompt,
                "max_tokens": MAX_TOKENS,
                "temperature": temperature,
                "seed": 7,
                "logprobs": true,
                "top_logprobs": TOP,
            }))
            .await;
            let at = format!("temperature {temperature}");
            covers(&at, &text, &entries, &finish);
            for e in &entries {
                let top = e["top_logprobs"].as_array().expect("top_logprobs");
                assert_eq!(top.len(), TOP, "{at}");
                for lp in std::iter::once(num(e)).chain(top.iter().map(num)) {
                    assert!(lp.is_finite() && lp <= 0.0, "{at}: {e}");
                }
                assert!(
                    top.windows(2).all(|w| num(&w[0]) >= num(&w[1])),
                    "{at}: not descending: {e}"
                );
                if num(e) > num(&top[TOP - 1]) {
                    assert!(
                        top.iter().any(|a| a["id"] == e["id"]),
                        "{at}: the chosen token is in the top {TOP} but not listed: {e}"
                    );
                }
            }

            // The first reply token: its alternatives, and its own value when it is the same
            // token, are the reference row's and do not move with temperature.
            let e = &entries[0];
            let id = e["id"].as_u64().expect("an id");
            assert!(
                (num(e) - reference(id)).abs() <= LOGPROB_BOUND,
                "{at}: token {id} reported {} against {}",
                num(e),
                reference(id)
            );
            for a in e["top_logprobs"].as_array().expect("top") {
                let aid = a["id"].as_u64().expect("an id");
                assert!(
                    (num(a) - reference(aid)).abs() <= LOGPROB_BOUND,
                    "{at}: alternative {aid} reported {} against {}",
                    num(a),
                    reference(aid)
                );
            }
            assert_eq!(e["top_logprobs"][0]["id"], greedy, "{at}");
            match &first {
                None => {
                    assert_eq!(id, greedy, "temperature 0 is greedy");
                    first = Some(e.clone());
                }
                Some(f) => {
                    assert_eq!(e["top_logprobs"], f["top_logprobs"], "{at}");
                    if e["id"] == f["id"] {
                        assert_eq!(e["logprob"], f["logprob"], "{at}");
                    }
                }
            }
        }

        // The legacy count `0`: the chosen tokens' entries, with no alternatives.
        let (text, entries, finish) = complete(serde_json::json!({
            "prompt": prompt,
            "max_tokens": MAX_TOKENS,
            "temperature": 0,
            "logprobs": 0,
        }))
        .await;
        server.abort();
        covers("logprobs 0", &text, &entries, &finish);
        let first = first.expect("the greedy run");
        assert_eq!(entries[0]["logprob"], first["logprob"]);
        for e in &entries {
            assert_eq!(e["top_logprobs"], serde_json::json!([]), "{e}");
        }
    }

    fn sample_tuning_report() -> infr_vulkan::tuning::TuningReport {
        infr_vulkan::tuning::TuningReport {
            device: infr_vulkan::tuning::DeviceFacts {
                name: "Test GPU".to_string(),
                vendor_id: 0x1002,
                device_id: 0x744c,
                driver: Some("MESA_RADV".to_string()),
                driver_version: 0x010203,
                arch: "AmdRdna3",
                integrated: false,
                compute_units: 96,
                subgroup_min: 32,
                subgroup_max: 64,
                wave64: false,
                max_shared_memory: 65536,
                matrix_units: true,
                dot_accelerated: true,
            },
            rows: vec![],
            params: vec![],
            rows_off: false,
        }
    }

    /// `infr tune show` inserts a `memory:` line immediately after `device:` (aligned with the
    /// 9-column header) for unlimited, capped, and non-binding limits, as well as `!live` and
    /// `uma` snapshots.
    #[test]
    fn tune_show_formats_memory_line_for_all_limit_states() {
        const GIB: u64 = 1 << 30;
        let report = sample_tuning_report();

        let unlimited = infr_vulkan::VramInfo {
            total: 24 * GIB,
            available: 20 * GIB,
            live: true,
            uma: false,
            limited_from: None,
            ..Default::default()
        };
        let text = format_tune_show(&report, &unlimited);
        let lines: Vec<&str> = text.lines().collect();
        assert!(lines[0].starts_with("device:  "), "{lines:?}");
        assert_eq!(lines[1], "memory:  20.00 GiB available / 24.00 GiB total");
        assert!(lines[2].starts_with("match:   "), "{lines:?}");

        let capped = infr_vulkan::VramInfo {
            total: 6 * GIB,
            available: 2 * GIB,
            live: true,
            uma: false,
            limited_from: Some(24 * GIB),
            configured_limit: Some(6 * GIB),
            ..Default::default()
        };
        let text = format_tune_show(&report, &capped);
        let lines: Vec<&str> = text.lines().collect();
        assert_eq!(
            lines[1],
            "memory:  2.00 GiB available / 6.00 GiB total (limit 6.00 GiB, capping 24.00 GiB device)"
        );

        let non_binding = infr_vulkan::VramInfo {
            total: 24 * GIB,
            available: 20 * GIB,
            live: true,
            uma: false,
            limited_from: None,
            configured_limit: Some(32 * GIB),
            ..Default::default()
        };
        let text = format_tune_show(&report, &non_binding);
        let lines: Vec<&str> = text.lines().collect();
        assert_eq!(
            lines[1],
            "memory:  20.00 GiB available / 24.00 GiB total (limit 32.00 GiB >= 24.00 GiB device, no effect)"
        );

        let static_uma_capped = infr_vulkan::VramInfo {
            total: 8 * GIB,
            available: 8 * GIB,
            live: false,
            uma: true,
            limited_from: Some(32 * GIB),
            configured_limit: Some(8 * GIB),
            ..Default::default()
        };
        let text = format_tune_show(&report, &static_uma_capped);
        let lines: Vec<&str> = text.lines().collect();
        assert_eq!(
            lines[1],
            "memory:  8.00 GiB available / 8.00 GiB total (static, unified; limit 8.00 GiB, capping 32.00 GiB device)"
        );

        let static_only = infr_vulkan::VramInfo {
            total: 16 * GIB,
            available: 16 * GIB,
            live: false,
            uma: false,
            limited_from: None,
            ..Default::default()
        };
        let text = format_tune_show(&report, &static_only);
        let lines: Vec<&str> = text.lines().collect();
        assert_eq!(
            lines[1],
            "memory:  16.00 GiB available / 16.00 GiB total (static)"
        );
    }

    /// `infr tune show --json` carries a `"memory"` object with the exact same fields as
    /// `GET /status`'s `DeviceMemory`.
    #[test]
    fn tune_json_reports_memory_for_all_limit_states() {
        const GIB: u64 = 1 << 30;
        let report = sample_tuning_report();

        let unlimited = infr_vulkan::VramInfo {
            total: 24 * GIB,
            available: 20 * GIB,
            live: true,
            uma: false,
            limited_from: None,
            ..Default::default()
        };
        let j = tune_json(&report, &unlimited);
        assert_eq!(
            j["memory"],
            serde_json::json!({
                "total_bytes": 24 * GIB,
                "available_bytes": 20 * GIB,
                "device_total_bytes": 24 * GIB,
                "limit_bytes": serde_json::Value::Null,
                "live": true,
                "unified": false,
            })
        );

        let capped = infr_vulkan::VramInfo {
            total: 6 * GIB,
            available: 2 * GIB,
            live: true,
            uma: false,
            limited_from: Some(24 * GIB),
            configured_limit: Some(6 * GIB),
            ..Default::default()
        };
        let j = tune_json(&report, &capped);
        assert_eq!(
            j["memory"],
            serde_json::json!({
                "total_bytes": 6 * GIB,
                "available_bytes": 2 * GIB,
                "device_total_bytes": 24 * GIB,
                "limit_bytes": 6 * GIB,
                "live": true,
                "unified": false,
            })
        );

        let non_binding = infr_vulkan::VramInfo {
            total: 16 * GIB,
            available: 16 * GIB,
            live: false,
            uma: true,
            limited_from: None,
            configured_limit: Some(32 * GIB),
            ..Default::default()
        };
        let j = tune_json(&report, &non_binding);
        assert_eq!(
            j["memory"],
            serde_json::json!({
                "total_bytes": 16 * GIB,
                "available_bytes": 16 * GIB,
                "device_total_bytes": 16 * GIB,
                "limit_bytes": 32 * GIB,
                "live": false,
                "unified": true,
            })
        );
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

    struct ScratchDir(std::path::PathBuf);

    impl ScratchDir {
        fn new(tag: &str) -> Self {
            static NEXT: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);
            let seq = NEXT.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
            let dir =
                std::env::temp_dir().join(format!("infr-cli-{tag}-{}-{seq}", std::process::id()));
            infr_plat::test_support::retry_denied(|| std::fs::create_dir_all(&dir))
                .expect("create temp dir");
            Self(dir)
        }
    }

    impl Drop for ScratchDir {
        fn drop(&mut self) {
            let _ = std::fs::remove_dir_all(&self.0);
        }
    }

    /// `model_id_of` keeps `file_stem()` for GGUF files, decodes `org/repo` for Hub refs and
    /// cached HF snapshots, preserves dots in local HF model directories (`.6B`), and
    /// canonicalises `.`/`..` paths.
    #[test]
    fn model_id_of_handles_gguf_hf_snapshots_and_local_dirs() {
        let root = ScratchDir::new("model-id");

        // 1. GGUF file -> file_stem().
        let gguf = root.0.join("Qwen3-0.6B-Q4_K_M.gguf");
        std::fs::write(&gguf, b"").expect("write dummy gguf");
        assert_eq!(
            model_id_of(gguf.to_str().unwrap(), &gguf),
            "Qwen3-0.6B-Q4_K_M"
        );
        assert_eq!(
            model_id_of("Qwen/Qwen3-0.6B:Q4_K_M", &gguf),
            "Qwen3-0.6B-Q4_K_M"
        );

        // 2. Cached HF snapshot dir: via repo ref (with or without hf:/quant/@VulkanN) and via
        //    direct snapshot path.
        let snap = root
            .0
            .join("models--Qwen--Qwen3-0.6B")
            .join("snapshots")
            .join("0123456789abcdef0123456789abcdef01234567");
        std::fs::create_dir_all(&snap).expect("create snapshot dir");
        assert_eq!(model_id_of("Qwen/Qwen3-0.6B", &snap), "Qwen/Qwen3-0.6B");
        assert_eq!(
            model_id_of("hf:Qwen/Qwen3-0.6B:3.0bpw", &snap),
            "Qwen/Qwen3-0.6B"
        );
        let (multi_ref, multi_dev) =
            parse_model_spec("Qwen/Qwen3-0.6B@Vulkan0").expect("parse multi spec");
        assert_eq!(multi_dev, Some(0));
        assert_eq!(model_id_of(multi_ref, &snap), "Qwen/Qwen3-0.6B");
        assert_eq!(
            model_id_of(snap.to_str().unwrap(), &snap),
            "Qwen/Qwen3-0.6B"
        );

        // 2b. Snapshot repo name containing `--` splits only on the first `--` (org/foo--bar).
        let snap_dashes = root
            .0
            .join("models--org--foo--bar")
            .join("snapshots")
            .join("fedcba9876543210fedcba9876543210fedcba98");
        std::fs::create_dir_all(&snap_dashes).expect("create dashed snapshot dir");
        assert_eq!(
            model_id_of(snap_dashes.to_str().unwrap(), &snap_dashes),
            "org/foo--bar"
        );

        // 2c. Snapshot reached through `sub/..` (where lexical `hf_snapshot_repo_id` misses and
        //     canonicalisation recovers the snapshot path).
        let snap_sub = snap.join("sub");
        std::fs::create_dir_all(&snap_sub).expect("create snapshot child dir");
        let snap_dot_dot = snap_sub.join("..");
        assert_eq!(
            model_id_of(snap_dot_dot.to_str().unwrap(), &snap_dot_dot),
            "Qwen/Qwen3-0.6B"
        );

        // 3. Local model directory with a dot in its name -> file_name(), never file_stem().
        let local = root.0.join("Qwen3-0.6B");
        std::fs::create_dir_all(&local).expect("create local model dir");
        assert_eq!(model_id_of(local.to_str().unwrap(), &local), "Qwen3-0.6B");

        // 4. Relative `.` and `..` directory paths resolve to their canonical directory name.
        let child = local.join("sub");
        std::fs::create_dir_all(&child).expect("create child dir");
        let dot_dot = child.join("..");
        assert_eq!(
            model_id_of(dot_dot.to_str().unwrap(), &dot_dot),
            "Qwen3-0.6B"
        );

        let expected_cwd_name = std::fs::canonicalize(".")
            .expect("canonicalize cwd")
            .file_name()
            .and_then(|s| s.to_str())
            .expect("cwd file name")
            .to_string();
        assert_eq!(
            model_id_of(".", std::path::Path::new(".")),
            expected_cwd_name
        );
    }

    /// Each model hosted by `infr multi` resolves its own `generation_config.json` defaults from
    /// the shared base `Config` and `PartialConfig`, while explicit user overrides win for both.
    #[test]
    fn per_model_sampling_defaults_stay_independent_across_models() {
        let root = ScratchDir::new("multi-sampling");
        let dir_a = root.0.join("model-a");
        let dir_b = root.0.join("model-b");
        std::fs::create_dir_all(&dir_a).expect("dir a");
        std::fs::create_dir_all(&dir_b).expect("dir b");
        std::fs::write(
            dir_a.join("generation_config.json"),
            r#"{"temperature": 0.2, "top_k": 10, "top_p": 0.8}"#,
        )
        .expect("write config a");
        std::fs::write(
            dir_b.join("generation_config.json"),
            r#"{"temperature": 0.9, "top_k": 50, "top_p": 0.99}"#,
        )
        .expect("write config b");

        let base = Arc::new(Config::default());
        let empty = PartialConfig::default();
        let cfg_a = apply_model_sampling_defaults(&base, &empty, &dir_a);
        let cfg_b = apply_model_sampling_defaults(&base, &empty, &dir_b);

        assert_eq!(cfg_a.sampling.temp, 0.2);
        assert_eq!(cfg_a.sampling.top_k, 10);
        assert_eq!(cfg_a.sampling.top_p, 0.8);

        assert_eq!(cfg_b.sampling.temp, 0.9);
        assert_eq!(cfg_b.sampling.top_k, 50);
        assert_eq!(cfg_b.sampling.top_p, 0.99);

        // User-specified `--temp` overrides both models while unspecified knobs remain per-model.
        let mut user_cfg = Config::default();
        user_cfg.sampling.temp = 0.5;
        let user_cfg = Arc::new(user_cfg);
        let mut user_spec = PartialConfig::default();
        user_spec.sampling.temp = Some(0.5);

        let cfg_a = apply_model_sampling_defaults(&user_cfg, &user_spec, &dir_a);
        let cfg_b = apply_model_sampling_defaults(&user_cfg, &user_spec, &dir_b);
        assert_eq!(cfg_a.sampling.temp, 0.5);
        assert_eq!(cfg_a.sampling.top_k, 10);
        assert_eq!(cfg_b.sampling.temp, 0.5);
        assert_eq!(cfg_b.sampling.top_k, 50);
    }

    /// `ensure_vulkan_backend` (and `tune_backend`) accepts the default or an explicit Vulkan
    /// device and refuses `cpu`, `metal`, and invalid `device.dev` values.
    #[test]
    fn ensure_vulkan_backend_refuses_non_vulkan_and_invalid_devices() {
        let mut cfg = Config::default();
        assert!(ensure_vulkan_backend(&cfg).is_ok());

        cfg.device.dev = Some("Vulkan0".into());
        assert!(ensure_vulkan_backend(&cfg).is_ok());

        for bad in ["cpu", "CPU", "metal", "Metal"] {
            cfg.device.dev = Some(bad.into());
            let err = ensure_vulkan_backend(&cfg).unwrap_err();
            assert!(
                err.to_string().contains("Vulkan"),
                "expected Vulkan error for `{bad}`, got: {err}"
            );
            assert!(
                tune_backend(&Arc::new(cfg.clone())).is_err(),
                "tune_backend must refuse `{bad}` before opening Vulkan"
            );
        }

        cfg.device.dev = Some("opencl0".into());
        assert!(ensure_vulkan_backend(&cfg).is_err());
        assert!(tune_backend(&Arc::new(cfg)).is_err());
    }

    /// `cmd_compare` and `cmd_compare_sweep` both gate the MTP arm on `mtp_enabled()`.
    #[test]
    fn compare_mtp_arm_respects_mtp_enabled() {
        assert!(!should_compare_mtp(false));
        assert_eq!(should_compare_mtp(true), infr_llama::mtp::mtp_enabled());
    }
}
