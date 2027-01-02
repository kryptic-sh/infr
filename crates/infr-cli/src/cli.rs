//! The command-line definitions: every subcommand, flag and value enum clap parses.

use crate::*;

/// `--diffusion-visual` and `INFR_DIFFUSION_VISUAL`: off (empty), `1` or `force`. Refused
/// otherwise, so a `true` meant to turn the view on is not ignored.
fn diffusion_visual_mode(raw: &str) -> Result<String, String> {
    match raw {
        "" | "1" | "force" => Ok(raw.to_string()),
        _ => Err("expected `1` or `force`".to_string()),
    }
}

#[derive(Parser)]
#[command(
    name = "infr",
    version,
    about = "Pure-Rust, Vulkan-first LLM inference engine"
)]
#[command(arg_required_else_help = true)]
pub struct Cli {
    #[command(subcommand)]
    pub(super) cmd: Option<Cmd>,

    /// Config file (TOML) — skips the default lookup, and is an ERROR if the path does not exist.
    /// Unset: the first existing of `./infr.toml`, `$XDG_CONFIG_HOME/infr/config.toml`,
    /// `~/.config/infr/config.toml` (an absent file is a no-op). Precedence, later wins:
    /// defaults < file < `INFR_*` env < flags.
    #[arg(long, value_name = "PATH", global = true)]
    pub(super) config: Option<PathBuf>,

    /// Set one config field: `--set kernels.vulkan.tune.attn_flash.splits=2`. Repeatable. The path
    /// is the CONFIG path (the same one the TOML file uses), never the `INFR_*` name — they are not
    /// 1:1. ADDITIVE to the dedicated flags: where both name the same field the dedicated flag wins
    /// and says so; the same path twice, or an unknown path, is an error.
    #[arg(long = "set", value_name = "PATH=VALUE", global = true)]
    pub(super) set: Vec<String>,

    /// Print shell completions to stdout and exit (packaging helper).
    #[arg(long, value_enum, value_name = "SHELL", hide = true)]
    pub(super) completions: Option<CompletionShell>,

    /// Print the man page (troff) to stdout and exit (packaging helper).
    #[arg(long, hide = true)]
    pub(super) man: bool,

    /// Write the root man page and one page per subcommand (troff) into DIR and exit (packaging
    /// helper).
    #[arg(long, value_name = "DIR", hide = true)]
    pub(super) man_dir: Option<PathBuf>,
}

/// Shells `--completions` can generate for: clap_complete's own shells plus nushell
/// (separate generator crate). Mirrors gpur's packaging-helper flags.
#[derive(Debug, Clone, Copy, PartialEq, Eq, clap::ValueEnum)]
pub enum CompletionShell {
    Bash,
    Zsh,
    Fish,
    Powershell,
    Elvish,
    Nushell,
}

impl CompletionShell {
    pub(super) fn generate(self, cmd: &mut clap::Command) {
        use clap_complete::Shell;
        let out = &mut std::io::stdout();
        match self {
            Self::Bash => clap_complete::generate(Shell::Bash, cmd, "infr", out),
            Self::Zsh => clap_complete::generate(Shell::Zsh, cmd, "infr", out),
            Self::Fish => clap_complete::generate(Shell::Fish, cmd, "infr", out),
            Self::Powershell => clap_complete::generate(Shell::PowerShell, cmd, "infr", out),
            Self::Elvish => clap_complete::generate(Shell::Elvish, cmd, "infr", out),
            Self::Nushell => {
                clap_complete::generate(clap_complete_nushell::Nushell, cmd, "infr", out)
            }
        }
    }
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
pub struct DeviceOpts {
    /// Device for the forward: a Vulkan GPU (`Vulkan0`/`Vulkan1`/…), `metal` (Apple GPU), or `cpu`
    /// (reference backend). Case-insensitive; matches llama.cpp's --dev. Unset = Metal on macOS,
    /// else the first discrete Vulkan GPU (falling back to device 0).
    #[arg(long)]
    pub(super) dev: Option<String>,
    /// Context window in tokens (`8192`, `256k`, or `50%` of the free-VRAM KV capacity). Config
    /// `device.ctx` / INFR_CTX. Default: the model's trained context, clamped to VRAM.
    #[arg(long, value_name = "TOKENS")]
    pub(super) ctx: Option<String>,
    /// Physical batch = tokens per forward = the prefill chunk (matches llama-bench -ub). Config
    /// `device.ubatch` / INFR_UBATCH. Unset = the engine's adaptive chunk policy.
    #[arg(long, visible_alias = "ub", short = 'u', value_name = "N")]
    pub(super) ubatch: Option<usize>,
    /// CPU threads (matches llama-bench -t). Config `device.threads`; configures rayon's global
    /// thread pool directly. Unset = one per physical core where the platform reports it
    /// (Windows), else every logical core (or an inherited `RAYON_NUM_THREADS`).
    #[arg(long, short = 't', value_name = "N")]
    pub(super) threads: Option<usize>,
}

impl DeviceOpts {
    /// Fold the flags into the CLI config layer. Called once, up front, before the model loads (so
    /// the resolved `Config` — and the rayon global thread pool configured from it — lands before
    /// any parallel work spins the rayon pool up or the session seam builds a backend).
    ///
    /// PRECEDENCE, unchanged: an explicit `--dev` OVERRIDES an inherited `INFR_DEV` because the CLI
    /// layer beats the env layer in the fold; an UNSET `--dev` specifies nothing, so the inherited
    /// `INFR_DEV` (or `[device] dev`) survives, and with neither the default is "first discrete GPU,
    /// else device 0". `--dev`/`INFR_DEV` share the ONE parser ([`parse_dev_spec`],
    /// `vulkan*`/`metal`/`cpu`, case-insensitive) and a garbage `--dev` still fails fast
    /// here, before anything is loaded. The deprecated `INFR_METAL`/`INFR_CPU` are still not
    /// written and still not read.
    pub(super) fn overrides(&self, layer: &mut PartialConfig) -> anyhow::Result<()> {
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
        // `-t 0` lets rayon choose its default thread count.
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
/// `INFR_MIN_P`/`INFR_SEED`/`INFR_MAX_NEW`/`INFR_THINK`) that the decode loop resolves, so
/// [`overrides`](SamplingOpts::overrides) fills the CLI config layer instead of writing the envs.
///
/// NOT on `bench`: bench pins greedy so its numbers are deterministic, so exposing sampling there
/// would be misleading. On `serve` these are the SERVER DEFAULTS — a per-request OpenAI field
/// (`temperature`/`top_p`/…) still overrides them via `GenParams::from_request`.
///
/// The layer is resolved BEFORE `apply_model_sampling_defaults` (which only fills a knob no layer
/// specified), so a flag the user passed wins and the rest fall back to the chat defaults.
#[derive(clap::Args)]
pub struct SamplingOpts {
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
    /// Min-p: keep tokens with probability ≥ p × the most likely token (0 = off). Config
    /// `sampling.min_p` / INFR_MIN_P. Default: GGUF `general.sampling.min_p` if present, else 0.0.
    #[arg(long = "min-p", value_name = "P")]
    min_p: Option<f32>,
    /// RNG seed for reproducible sampling. Config `sampling.seed` / INFR_SEED. Unset = seeded from
    /// the clock.
    #[arg(long, value_name = "N")]
    seed: Option<u64>,
    /// Max tokens to generate per reply. Config `sampling.max_new` / INFR_MAX_NEW. (No short flag:
    /// `-n` is taken by bench's `--n-gen` and serve's `--parallel`.)
    #[arg(long = "max-new", value_name = "N")]
    max_new: Option<usize>,
    /// Force reasoning OFF for models that emit `<think>` (config `sampling.think = false` /
    /// INFR_THINK=0). Thinking is on by default where the template supports it.
    #[arg(long = "no-think", conflicts_with = "think")]
    no_think: bool,
    /// Force reasoning ON, overriding an inherited INFR_THINK=0 (`sampling.think = true`).
    #[arg(long)]
    think: bool,
}

impl SamplingOpts {
    /// Fold the passed flags into the CLI config layer. Only a flag the user actually set specifies
    /// anything, so an unset knob is left for the file/env layers, `apply_model_sampling_defaults`,
    /// or the reader default — in that order.
    pub(super) fn overrides(&self, layer: &mut PartialConfig) {
        if let Some(t) = self.temp {
            layer.sampling.temp = Some(t);
        }
        if let Some(k) = self.top_k {
            layer.sampling.top_k = Some(k);
        }
        if let Some(p) = self.top_p {
            layer.sampling.top_p = Some(p);
        }
        if let Some(p) = self.min_p {
            layer.sampling.min_p = Some(p);
        }
        if let Some(s) = self.seed {
            layer.sampling.seed = Some(Some(s));
        }
        if let Some(m) = self.max_new {
            layer.sampling.max_new = Some(m);
        }
        // `--no-think`/`--think` are mutually exclusive (clap `conflicts_with`); each sets
        // `sampling.think`.
        if self.no_think {
            layer.sampling.think = Some(false);
        } else if self.think {
            layer.sampling.think = Some(true);
        }
    }
}

/// The shared speculative-decoding flags for `run`/`serve` — the sibling of [`DeviceOpts`] and
/// [`SamplingOpts`]. Folds into `spec.draft` / `spec.k` / `spec.ngram` (`INFR_SPEC_DRAFT` /
/// `INFR_SPEC_K` / `INFR_SPEC_NGRAM`).
#[derive(clap::Args)]
pub struct SpecOpts {
    /// Draft model GGUF path for speculative decoding. Config `spec.draft` / INFR_SPEC_DRAFT.
    #[arg(long, value_name = "PATH")]
    pub(super) draft: Option<PathBuf>,
    /// Upper bound on draft tokens proposed per verify round. Config `spec.k` / INFR_SPEC_K.
    #[arg(long = "spec-k", value_name = "N")]
    pub(super) spec_k: Option<usize>,
    /// Enable draft-free prompt-lookup / n-gram speculative decoding. Config `spec.ngram` /
    /// INFR_SPEC_NGRAM.
    #[arg(long = "spec-ngram", conflicts_with = "draft")]
    pub(super) spec_ngram: bool,
}

impl SpecOpts {
    /// Fold the passed speculative flags into the CLI config layer.
    pub(super) fn overrides(&self, layer: &mut PartialConfig) {
        if let Some(path) = &self.draft {
            layer.spec.draft = Some(Some(path.clone()));
        }
        if let Some(k) = self.spec_k {
            layer.spec.k = Some(k);
        }
        if self.spec_ngram {
            layer.spec.ngram = Some(true);
        }
    }
}

/// The shared run-time rope-scaling flags for `run`/`serve`/`launch`/`bench` — the sibling of
/// [`DeviceOpts`]. Folds into `rope.scaling` / `rope.scale` / `rope.yarn_orig_ctx`
/// (`INFR_ROPE_SCALING` / `INFR_ROPE_SCALE` / `INFR_ROPE_YARN_ORIG_CTX`), matching llama.cpp's
/// `--rope-scaling yarn --rope-scale N --yarn-orig-ctx M`.
#[derive(clap::Args)]
pub struct RopeOpts {
    /// Run-time rope scaling mode (`file` or `yarn`). Config `rope.scaling` / INFR_ROPE_SCALING.
    /// Default: `file` (use whatever the model file declares).
    #[arg(long = "rope-scaling", value_name = "MODE")]
    pub(super) rope_scaling: Option<String>,
    /// YaRN rope scale factor (finite number above 1; required with `--rope-scaling yarn`).
    /// Config `rope.scale` / INFR_ROPE_SCALE.
    #[arg(long = "rope-scale", value_name = "FACTOR")]
    pub(super) rope_scale: Option<f32>,
    /// Original trained context length for YaRN's ramp (`n_ctx_orig_yarn`). Unset = the file's
    /// `rope.scaling.original_context_length`, else its `context_length`. Config
    /// `rope.yarn_orig_ctx` / INFR_ROPE_YARN_ORIG_CTX.
    #[arg(long = "yarn-orig-ctx", value_name = "N")]
    pub(super) yarn_orig_ctx: Option<usize>,
}

impl RopeOpts {
    /// Fold the passed run-time rope-scaling flags into the CLI config layer.
    pub(super) fn overrides(&self, layer: &mut PartialConfig) -> anyhow::Result<()> {
        if let Some(mode) = self.rope_scaling.as_deref() {
            let scaling: infr_core::config::RopeScaling = mode.parse().map_err(|()| {
                anyhow::anyhow!("invalid --rope-scaling `{mode}` (expected `file` or `yarn`)")
            })?;
            layer.rope.scaling = Some(scaling);
        }
        if let Some(scale) = self.rope_scale {
            anyhow::ensure!(
                scale.is_finite() && scale > 1.0,
                "invalid --rope-scale `{scale}`: YaRN needs a finite factor above 1"
            );
            layer.rope.scale = Some(Some(scale));
        }
        if let Some(orig_ctx) = self.yarn_orig_ctx {
            anyhow::ensure!(
                orig_ctx > 0,
                "invalid --yarn-orig-ctx `0`: expected a context length"
            );
            layer.rope.yarn_orig_ctx = Some(Some(orig_ctx));
        }
        Ok(())
    }
}

/// The flags `infr serve` and `infr launch` share: a chat-template override, plus the device,
/// sampling, speculative, and rope-scaling flags every served model resolves from the config.
#[derive(clap::Args)]
pub struct ServeOpts {
    /// Path to a Jinja2 chat-template file overriding the model's embedded
    /// `tokenizer.chat_template` (and allowing models without one). Config
    /// `chat.template_file` / INFR_CHAT_TEMPLATE_FILE.
    #[arg(long = "chat-template-file", value_name = "PATH")]
    pub(super) chat_template_file: Option<PathBuf>,
    /// Shared device flags; on `serve` and `launch` a `--ctx` token count is the PER-SLOT window
    /// (divided from the VRAM fit when unset), and a percentage is a share of that fit divided
    /// among the slots.
    #[command(flatten)]
    pub(super) device: DeviceOpts,
    /// Sampling flags are the SERVER DEFAULTS — a per-request field still overrides them.
    #[command(flatten)]
    pub(super) sampling: SamplingOpts,
    /// Speculative decoding flags (`--draft`, `--spec-k`, `--spec-ngram`).
    #[command(flatten)]
    pub(super) spec: SpecOpts,
    /// Run-time rope-scaling flags (`--rope-scaling`, `--rope-scale`, `--yarn-orig-ctx`).
    #[command(flatten)]
    pub(super) rope: RopeOpts,
}

impl ServeOpts {
    /// Fold the flags into the CLI config layer, as [`DeviceOpts`], [`SamplingOpts`],
    /// [`SpecOpts`], and [`RopeOpts`] do.
    pub(super) fn overrides(&self, layer: &mut PartialConfig) -> anyhow::Result<()> {
        self.device.overrides(layer)?;
        self.sampling.overrides(layer);
        self.spec.overrides(layer);
        self.rope.overrides(layer)?;
        if let Some(path) = &self.chat_template_file {
            layer.chat.template_file = Some(Some(path.clone()));
        }
        Ok(())
    }
}

/// Coding harnesses `infr launch` can run against an embedded `infr serve` instance.
#[derive(Clone, Copy, Debug, PartialEq, Eq, clap::ValueEnum)]
pub enum LaunchHarness {
    /// Claude Code (`claude`), via Anthropic's `/v1/messages` endpoint.
    Claude,
    /// OpenAI Codex (`codex`), via OpenAI's `/v1/responses` endpoint.
    Codex,
    /// herder (`hrdr`), via OpenAI's `/v1/chat/completions` endpoint.
    Hrdr,
    /// OpenCode (`opencode`), via OpenAI's `/v1/chat/completions` endpoint.
    Opencode,
    /// Aider (`aider`), via OpenAI's `/v1/chat/completions` endpoint.
    Aider,
    /// Goose (`goose`), via OpenAI's `/v1/chat/completions` endpoint.
    Goose,
    /// Qwen Code (`qwen`), via OpenAI's `/v1/chat/completions` endpoint.
    Qwen,
    /// OpenHands (`openhands`), via OpenAI's `/v1/chat/completions` endpoint.
    Openhands,
    /// Hermes Agent (`hermes`), via OpenAI's `/v1/chat/completions` endpoint.
    Hermes,
    /// Pi Coding Agent (`pi`), via OpenAI's `/v1/chat/completions` endpoint.
    Pi,
    /// Oh My Pi (`omp`), via OpenAI's `/v1/chat/completions` endpoint.
    Omp,
    /// Charm Crush (`crush`), via OpenAI's `/v1/chat/completions` endpoint.
    Crush,
    /// Mistral Vibe (`vibe`), via OpenAI's `/v1/chat/completions` endpoint.
    Vibe,
    /// Run any command (`-- <CMD> [ARGS...]` or `--bin <CMD>`) with OpenAI, Anthropic, and `INFR_*`
    /// environment variables pointing at the embedded server.
    Exec,
}

impl LaunchHarness {
    /// Default executable name searched on `PATH` when `--bin` / `INFR_LAUNCH_BIN` is unset.
    /// Returns `""` for `Exec`, which takes its command from `-- <CMD>` or `--bin`.
    pub const fn default_bin(self) -> &'static str {
        match self {
            Self::Claude => "claude",
            Self::Codex => "codex",
            Self::Hrdr => "hrdr",
            Self::Opencode => "opencode",
            Self::Aider => "aider",
            Self::Goose => "goose",
            Self::Qwen => "qwen",
            Self::Openhands => "openhands",
            Self::Hermes => "hermes",
            Self::Pi => "pi",
            Self::Omp => "omp",
            Self::Crush => "crush",
            Self::Vibe => "vibe",
            Self::Exec => "",
        }
    }

    /// CLI value name (`infr launch <cli_name>`).
    pub const fn cli_name(self) -> &'static str {
        match self {
            Self::Exec => "exec",
            _ => self.default_bin(),
        }
    }

    /// Human-readable harness name for diagnostics and exit errors.
    pub const fn display_name(self) -> &'static str {
        match self {
            Self::Claude => "Claude Code",
            Self::Codex => "Codex",
            Self::Hrdr => "hrdr",
            Self::Opencode => "opencode",
            Self::Aider => "Aider",
            Self::Goose => "Goose",
            Self::Qwen => "Qwen Code",
            Self::Openhands => "OpenHands",
            Self::Hermes => "Hermes Agent",
            Self::Pi => "Pi",
            Self::Omp => "Oh My Pi",
            Self::Crush => "Crush",
            Self::Vibe => "Mistral Vibe",
            Self::Exec => "exec",
        }
    }
}

/// What `infr tune check` scores a device against. One variant today: clap derives the flag's
/// accepted values, its help and its usage error from this enum, so another reference is
/// another variant here.
#[derive(Clone, Copy, Debug, PartialEq, Eq, clap::ValueEnum)]
pub enum Against {
    /// The CPU backend's reference mode, the one reference every GPU is held to.
    CpuReference,
}

/// Output format for `infr compare` (stdout and `--out-dir`).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, clap::ValueEnum)]
pub enum CompareFormat {
    /// Device-page Markdown summary table (`Run` column filled) and `### Runs` provenance list.
    #[default]
    Md,
    /// One JSON document carrying a top-level `run` provenance object and the measured rows.
    Json,
}

/// `infr tune` actions.
#[derive(Subcommand)]
pub enum TuneCmd {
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
pub enum Cmd {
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
    /// Print host, backend, GPU, and multi-GPU P2P diagnostics for support and testing.
    Doctor {
        /// Emit machine-readable JSON instead of human-readable text.
        #[arg(long)]
        json: bool,
    },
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
        /// verification against piped stdout. Any other value is refused; an empty one is off. CLI
        /// presentation only — NOT a `Config` field, so it never reaches the forward.
        #[arg(
            long = "diffusion-visual",
            value_name = "MODE",
            num_args = 0..=1,
            default_missing_value = "1",
            default_value = "",
            value_parser = diffusion_visual_mode,
            env = "INFR_DIFFUSION_VISUAL",
            hide_env = true
        )]
        diffusion_visual: String,
        /// Path to a Jinja2 chat-template file overriding the model's embedded
        /// `tokenizer.chat_template` (and allowing models without one). Config
        /// `chat.template_file` / INFR_CHAT_TEMPLATE_FILE.
        #[arg(long = "chat-template-file", value_name = "PATH")]
        chat_template_file: Option<PathBuf>,
        #[command(flatten)]
        device: DeviceOpts,
        #[command(flatten)]
        sampling: SamplingOpts,
        #[command(flatten)]
        spec: SpecOpts,
        #[command(flatten)]
        rope: RopeOpts,
    },
    /// Start the HTTP API, OpenAI's and Anthropic's Messages (auto-pulls if missing).
    Serve {
        /// Model(s) to serve (path or Hugging Face `org/repo[:quant]`). One model runs pinned and
        /// eagerly loaded; multiple models (or none when `[serve.models.<id>]` is configured in
        /// `infr.toml`) run under the model manager.
        models: Vec<String>,
        /// Where to listen: `IP:PORT`, or `unix:/absolute/path` for a Unix socket that only this
        /// user can open (Linux and macOS).
        #[arg(long, default_value = "127.0.0.1:8080")]
        addr: String,
        /// Concurrent generation slots (llama-server's `-np`). N requests generate at once, each
        /// with its own KV cache, taking turns on the GPU at token granularity; the (N+1)'th queues.
        ///
        /// Each slot owns a full KV cache, so the DEFAULT per-slot context is the VRAM-fit window
        /// divided by N: the N slots together stay inside the same VRAM budget one slot is held to,
        /// and raising `-np` can never OOM a box that `-np 1` fit. The visible cost is a smaller
        /// per-request window. Pass `--ctx` to pin the per-slot window instead: the part of
        /// `N * ctx` that does not fit in VRAM spills to system RAM (`kv.overflow`, on by default),
        /// and where it cannot spill, the start is refused.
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
        #[command(flatten)]
        serve: ServeOpts,
    },
    /// Start `infr serve` on a loopback port and open a coding harness pointed at it, already set
    /// up for the served model; the harness's own arguments (or `<CMD> [ARGS...]` for `exec`)
    /// follow `--`.
    Launch {
        /// Coding harness to launch (`claude`, `codex`, `hrdr`, `opencode`, `aider`, `goose`,
        /// `qwen`, `openhands`, `hermes`, `pi`, `omp`, `crush`, `vibe`, or `exec`).
        #[arg(value_enum)]
        harness: LaunchHarness,
        model: String,
        /// Loopback port the embedded server binds (`127.0.0.1:<PORT>`). Unset or `0` picks a
        /// free ephemeral port, so several `infr launch` sessions never collide.
        #[arg(long, value_name = "PORT")]
        port: Option<u16>,
        /// Concurrent generation slots: `--parallel`, `--np` and `-n` are the same flag as
        /// `infr serve`'s. Unset means TWO, so a side request or subagent takes a slot of its own
        /// instead of evicting the conversation's prefix cache; `--slots 1` is honoured and warns.
        /// A `--ctx` token count is per slot, and the context per slot is passed to the harness.
        #[arg(
            long = "slots",
            visible_aliases = ["parallel", "np"],
            short = 'n',
            value_name = "N"
        )]
        parallel: Option<usize>,
        /// Harness binary to run (defaults to the selected harness on PATH, or the first argument
        /// after `--` for `exec`); `INFR_LAUNCH_BIN` overrides it.
        #[arg(long = "bin", value_name = "PATH", env = "INFR_LAUNCH_BIN")]
        bin: Option<PathBuf>,
        #[command(flatten)]
        serve: ServeOpts,
        /// Arguments for the harness itself, after `--`.
        #[arg(last = true, allow_hyphen_values = true, value_name = "HARNESS_ARGS")]
        harness_args: Vec<std::ffi::OsString>,
    },
    /// Host SEVERAL models (or multiple load-balanced replicas of the same model) at once, each
    /// pinned to a physical GPU, on ONE HTTP server (routed by model name). Data-parallel
    /// multi-device serving: `infr multi qwen@Vulkan0 gemma@Vulkan1` runs two models concurrently
    /// on two GPUs, and `infr multi qwen@Vulkan0 qwen@Vulkan1` load-balances replicas of `qwen`
    /// across both GPUs (least-loaded first, round-robin on ties). Each spec is `MODEL[@VulkanN]`
    /// (a `.gguf` path or an `org/repo[:quant]` HF ref, optionally with a device suffix); omit
    /// `@VulkanN` to round-robin the specs across the enumerated Vulkan devices. Vulkan seam only
    /// (the concurrent engine) — `INFR_DEV=cpu`/`INFR_DEV=metal`/diffusion-gemma models aren't
    /// hosted here.
    Multi {
        /// Model specs `MODEL[@VulkanN]`, one per hosted model. At least one; devices without a
        /// suffix are assigned round-robin over the enumerated GPUs.
        #[arg(num_args = 1.., required = true, value_name = "MODEL[@VulkanN]")]
        models: Vec<String>,
        /// Where to listen: `IP:PORT`, or `unix:/absolute/path` for a Unix socket that only this
        /// user can open (Linux and macOS).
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
    ///
    /// A diffusion-gemma model given none of -p, -n and -d runs fixed chat prompts instead: a
    /// coding task (the main figure), a short question and a long document, each through the
    /// model's chat template with a reply of at most 512 tokens that ends where the model ends
    /// it, one run per seed (-r seeds); then the worst case, `-p 0 -n 128`.
    ///
    /// An embedding-only model takes -p alone and reports prompt tokens and embeddings per second.
    Bench {
        model: String,
        /// Prompt tokens to process (prefill). pp throughput = n_prompt / time. [default: 512]
        #[arg(short = 'p', long = "n-prompt")]
        n_prompt: Option<usize>,
        /// Tokens to generate (decode). tg throughput = n_gen / time. Set -p 0 to measure decode.
        /// [default: 0]
        #[arg(short = 'n', long = "n-gen")]
        n_gen: Option<usize>,
        /// Context depth pre-filled (untimed) before measuring — matches llama-bench -d.
        /// [default: 0]
        #[arg(short = 'd', long = "n-depth")]
        depth: Option<usize>,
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
        /// needs is refused, never repeated. Every result line names its workload. On a
        /// diffusion-gemma model only `prompt:coding`, `prompt:question` or `prompt:document`,
        /// which runs that one chat prompt (no -p, -n or -d).
        #[arg(long, value_name = "WORKLOAD")]
        workload: Option<String>,
        /// Busy-wait this long before each rep, after the depth is truncated to, restored or
        /// refilled, with no GPU work meanwhile (Vulkan). `infr compare` passes llama-bench's
        /// restore time at depth, so that both tools' reps start on a card equally idle.
        #[arg(long, value_name = "MS", default_value_t = 0.0)]
        rep_pause_ms: f64,
        /// Also measure the MTP self-speculative decode arm alongside the baseline (`mtp<n>` line;
        /// `mtp_ts`, `mtp_ratio`, `alpha`, ... in `--json`). Needs a dense qwen35 model whose MTP
        /// head infr can load (`nextn_predict_layers == 1`, not `prism.hadamard`), `-n > 0`, no
        /// `--pg`, and one Vulkan or Metal device. `llama-bench` has no MTP option at all —
        /// llama.cpp's MTP is `llama-cli --spec-type draft-mtp` — so plain `infr bench` matches
        /// `llama-bench`: it never loads an MTP head, and this flag is infr's own extra arm.
        #[arg(long)]
        mtp: bool,
        /// Shared device/config flags: `--dev` (Vulkan/metal/cpu), `-u`/`--ubatch`, `-t`/`--threads`
        /// (`--ctx` is accepted too; it just sets INFR_CTX).
        #[command(flatten)]
        device: DeviceOpts,
        #[command(flatten)]
        rope: RopeOpts,
    },
    /// Compare infr vs llama.cpp on coding-agent-shaped workloads (long context, replies at depth,
    /// whole turns). Shells out to `infr bench` and `llama-bench` with matching flags, same model+GPU.
    Compare {
        /// Model(s): one for the deep coding-agent scenarios, several with --sweep or --standard.
        #[arg(num_args = 1.., required = true)]
        models: Vec<String>,
        /// Survey mode: for EVERY model given, measure pp512@d0 / tg128@d0 / tg64 and pp4 at
        /// `--sweep-depth` on both tools and print a gap matrix + the worst ratios — the quick
        /// "where are we behind llama.cpp" sweep. Without it, the single model gets the deep
        /// coding-agent scenarios below.
        #[arg(long, conflicts_with = "standard")]
        sweep: bool,
        /// The benchmark standard (docs/plan/benchmark-standard.md) on EVERY model given: the
        /// shallow, continuity, first-prompt and per-depth cells, with the depths from `--ctx`,
        /// the reply from `--gen` and the turns from `--turn`. Each cell runs twice per tool in
        /// ABBA order (infr, llama.cpp, llama.cpp, infr; llama.cpp first at depth, where infr's
        /// reps pause as long as llama-bench's restore) at `-r` counted reps or more each (see
        /// `-r`), and prints a
        /// `Model | Quant | Shape | infr t/s | llama.cpp t/s | infr/llama` markdown table. A cell
        /// whose depth + prompt + reply passes the model's trained context, or that does not fit
        /// the device, is listed as `not run: context` or `not run: memory`, a tool failure as
        /// `error: <last line>`, and a cell where one tool failed on its second round keeps the
        /// first as `<t/s> (partial: <cause>)` with no ratio; none is dropped. A cell where a
        /// counted rep of either tool fell under half of that tool's fastest rep is listed as
        /// `not comparable: slow reps`, with no ratio. A model that does
        /// not resolve, is not supported (diffusion-gemma) or whose context cannot be read is a
        /// row of its own (`error: …`, `not run: unsupported`, `not run: context unknown (…)`).
        /// A long run: each cell is four bench processes, so pick `--ctx` depths and models to
        /// fit the time.
        #[arg(long, conflicts_with = "sweep")]
        standard: bool,
        /// Output format for stdout and `--out-dir` across all `compare` modes: `md` (default,
        /// device-page Markdown table with `Run` filled and `### Runs` provenance) or `json` (one
        /// JSON object with a top-level `run` record and the measured rows). In `--standard`,
        /// progress rows go to stderr when `--format json` is selected; a run ended by `SIGINT`
        /// or `SIGTERM` starts no further process and still prints the whole plan (`complete`
        /// false, unmeasured cells as `not run: stopped` or `partial: stopped`).
        #[arg(long, value_enum, default_value_t = CompareFormat::Md)]
        format: CompareFormat,
        /// Write the completed run's output (in the chosen `--format`) to
        /// `<DIR>/<utc>-<sha>[-dirty]-<device>.<md|json>` without replacing existing files, and
        /// print the written path on stderr. Interrupted or failed runs write no final file.
        #[arg(long = "out-dir", value_name = "DIR")]
        out_dir: Option<PathBuf>,
        /// Optional host label recorded in the run provenance (the hostname is never recorded).
        #[arg(long = "host-label", value_name = "NAME")]
        host_label: Option<String>,
        /// Build type of the `llama-bench` binary (for example `Release`), recorded as given or
        /// `not recorded` when omitted.
        #[arg(long = "llama-build-type", value_name = "TYPE")]
        llama_build_type: Option<String>,
        /// With `--standard`: keep the JSON object in FILE, replaced whole before the first
        /// cell and after every cell, so that a run that is killed or crashes leaves what it
        /// measured. Until the run ends `complete` is false and the cells not come to are
        /// `not run: not reached`. A FILE that cannot be written fails before anything is
        /// measured; a later write that fails is warned of, and fails the command where the
        /// last one did.
        #[arg(
            long,
            requires = "standard",
            conflicts_with = "sweep",
            value_name = "FILE"
        )]
        json_out: Option<PathBuf>,
        /// Depth of the sweep's at-depth cells (`tg64@d<N>`, `pp4@d<N>`).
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
        /// The least counted repetitions per measurement; the reported value is their average. At
        /// depth 0 each tool's leading reps up to 1 s of timed work are left out, at depth the
        /// first; a run of short reps counts at least 20, and is run again where needed
        /// (docs/perf/benchmarking.md, "The warm-up before a figure").
        #[arg(short = 'r', long, default_value_t = 3)]
        reps: usize,
        /// Pin the ubatch (per-forward chunk) on both tools. 0 = each tool's own default.
        #[arg(short = 'u', long = "ubatch-size", default_value_t = 0)]
        ubatch: usize,
        /// Session depths D and prefill sizes (coding-agent scale), comma-separated; 16384 is 16k.
        /// `--standard` refuses a cell whose depth + prompt + reply passes the model's context.
        #[arg(long, value_delimiter = ',', default_values_t = [16384usize, 32768])]
        ctx: Vec<usize>,
        /// Reply length for the decode-at-depth scenario.
        #[arg(long = "gen", default_value_t = 256)]
        gen_tokens: usize,
        /// Session turns as `P,G` (ingest P tokens, generate G). Repeat the flag for several
        /// shapes; `--turn 8192,512` adds the large turn.
        #[arg(long = "turn", default_values_t = ["2048,256".to_string()])]
        turns: Vec<String>,
        /// Path to the llama-bench binary.
        #[arg(long, default_value = "llama-bench")]
        llama_bench: String,
    },
}

/// `infr bench --workload`, parsed and its text read before any model loads, so a mistyped
/// workload or an unreadable file fails before the load does.
pub enum WorkloadArg {
    LlamaBench,
    Text {
        label: String,
        text: std::borrow::Cow<'static, str>,
    },
    /// One of the diffusion-gemma bench's chat prompts.
    Prompt(infr_llama::BenchPrompt),
}

impl WorkloadArg {
    pub(super) fn parse(arg: &str) -> anyhow::Result<Self> {
        if arg == "llama-bench" {
            return Ok(Self::LlamaBench);
        }
        if arg == "text" {
            return Ok(Self::Text {
                label: arg.to_string(),
                text: std::borrow::Cow::Borrowed(infr_llama::BENCH_TEXT_BUILTIN),
            });
        }
        if let Some(prompt) = arg
            .strip_prefix("prompt:")
            .and_then(infr_llama::BenchPrompt::from_name)
        {
            return Ok(Self::Prompt(prompt));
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
                let prompts = infr_llama::BenchPrompt::ALL_MAIN_FIRST
                    .map(|p| format!("`prompt:{}`", p.name()))
                    .join(", ");
                anyhow::bail!(
                    "--workload takes `llama-bench`, `text`, `text:FILE` or, for diffusion-gemma, \
                     one of {prompts}, not `{arg}`"
                )
            }
        }
    }

    /// The workload `model` runs: a text tokenized by its own tokenizer.
    pub(super) fn load(
        &self,
        model: &infr_llama::SeamModel,
    ) -> anyhow::Result<infr_llama::BenchWorkload> {
        match self {
            Self::LlamaBench => Ok(infr_llama::BenchWorkload::LlamaBench),
            Self::Text { label, text } => model.bench_text(label.clone(), text),
            Self::Prompt(p) => anyhow::bail!(
                "`--workload prompt:{}` is a diffusion-gemma bench prompt",
                p.name()
            ),
        }
    }
}

#[cfg(test)]
#[path = "cli_tests.rs"]
mod tests;
