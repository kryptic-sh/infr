//! The self-describing run record (`RunInfo`), probes (git fork, `gatr perf`, Vulkan tuning),
//! run-record redaction, and rendering for both `--format json` (`"run"`) and `--format md` (`### Runs`).

use super::cells::split_model_name;
use super::reps::{DRIFT_MAX, MAX_RUN_REPS, SLOW_REP_SHARE, WARMUP_WORK_SECS};
use infr_core::config::manifest::SECRET_KEYS;
use infr_core::config::{Config, ConfigOverrides, TuneLevel};
use infr_plat::host::{NOT_RECORDED, display_or_not_recorded};
use infr_plat::load::format_load_1min;
use serde_json::{Value, json};
use std::path::{Path, PathBuf};
use std::time::SystemTime;

/// Which `infr compare` mode produced the run.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum CompareMode {
    Standard,
    Sweep,
    Single,
}

impl CompareMode {
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Standard => "standard",
            Self::Sweep => "sweep",
            Self::Single => "single",
        }
    }
}

/// Resolved `infr bench --json` `"device"` fields recorded in the run provenance.
#[derive(Debug, Clone, PartialEq, Eq, Default)]
pub struct InfrDeviceInfo {
    pub index: Option<u64>,
    pub name: Option<String>,
    pub vendor: Option<String>,
    pub backend: Option<String>,
    pub driver_name: Option<String>,
    pub driver_version: Option<String>,
}

impl InfrDeviceInfo {
    pub fn from_json(v: &Value) -> Option<Self> {
        let obj = v.as_object()?;
        Some(Self {
            index: obj.get("index").and_then(Value::as_u64),
            name: obj.get("name").and_then(Value::as_str).map(str::to_string),
            vendor: obj
                .get("vendor")
                .and_then(Value::as_str)
                .map(str::to_string),
            backend: obj
                .get("backend")
                .and_then(Value::as_str)
                .map(str::to_string),
            driver_name: obj
                .get("driver_name")
                .and_then(Value::as_str)
                .map(str::to_string),
            driver_version: obj
                .get("driver_version")
                .and_then(Value::as_str)
                .map(str::to_string),
        })
    }

    pub fn to_json(&self) -> Value {
        json!({
            "index": self.index,
            "name": self.name,
            "vendor": self.vendor,
            "backend": self.backend,
            "driver_name": self.driver_name,
            "driver_version": self.driver_version,
        })
    }
}

/// Device fields reported by `llama-bench -o json`.
#[derive(Debug, Clone, PartialEq, Eq, Default)]
pub struct LlamaDeviceInfo {
    pub gpu_info: Option<String>,
    pub backends: Option<String>,
    pub cpu_info: Option<String>,
}

impl LlamaDeviceInfo {
    pub fn from_json(row: &Value) -> Option<Self> {
        let obj = row.as_object()?;
        let field = |k: &str| {
            obj.get(k)
                .and_then(Value::as_str)
                .map(str::trim)
                .filter(|s| !s.is_empty())
                .map(str::to_string)
        };
        let info = Self {
            gpu_info: field("gpu_info"),
            backends: field("backends"),
            cpu_info: field("cpu_info"),
        };
        (info.gpu_info.is_some() || info.backends.is_some() || info.cpu_info.is_some())
            .then_some(info)
    }

    pub fn to_json(&self) -> Value {
        json!({
            "gpu_info": self.gpu_info,
            "backends": self.backends,
            "cpu_info": self.cpu_info,
        })
    }
}

/// Host hardware and OS identity. Hostname is never recorded.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct RunHost {
    pub os: Option<String>,
    pub cpu: Option<String>,
    pub ram_bytes: Option<u64>,
    pub label: Option<String>,
}

impl RunHost {
    pub fn probe(label: Option<&str>) -> Self {
        Self {
            os: infr_plat::host::os_kernel(),
            cpu: infr_plat::host::cpu_model(),
            ram_bytes: infr_plat::mem::total(),
            label: label
                .map(str::trim)
                .filter(|s| !s.is_empty())
                .map(str::to_string),
        }
    }

    pub fn to_json(&self) -> Value {
        json!({
            "os": self.os,
            "cpu": self.cpu,
            "ram_bytes": self.ram_bytes,
            "label": self.label,
        })
    }
}

/// `llama-bench` binary, build metadata, and detected git checkout provenance.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct RunLlama {
    pub binary: String,
    pub build_commit: Option<String>,
    pub build_number: Option<u64>,
    pub fork: Option<String>,
    pub checkout_commit: Option<String>,
    pub checkout_matches_build: Option<bool>,
    pub build_type: Option<String>,
}

impl RunLlama {
    pub fn to_json(&self) -> Value {
        json!({
            "binary": self.binary,
            "build_commit": self.build_commit,
            "build_number": self.build_number,
            "fork": self.fork,
            "checkout_commit": self.checkout_commit,
            "checkout_matches_build": self.checkout_matches_build,
            "build_type": self.build_type,
        })
    }
}

/// Held `gatr perf` lock metadata (never `host`, `cwd`, or `command`).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct GatrPerfWindow {
    pub what: String,
    pub start_utc: String,
    pub end_utc: String,
}

impl GatrPerfWindow {
    pub fn to_json(&self) -> Value {
        json!({
            "what": self.what,
            "start_utc": self.start_utc,
            "end_utc": self.end_utc,
        })
    }
}

/// Settings active for the run, redacted of secrets and home directories.
#[derive(Debug, Clone, PartialEq)]
pub struct RunSettings {
    pub reps: usize,
    pub rounds: usize,
    pub arm_order: String,
    pub ngl: usize,
    pub ubatch: Option<usize>,
    pub threads: Option<usize>,
    pub config_file: Option<String>,
    pub tuning_hash: Option<String>,
    pub tuning_match_key: Option<String>,
    pub set_overrides: Vec<String>,
    pub infr_tune: Vec<String>,
    pub depth_note: Option<String>,
}

impl RunSettings {
    pub fn to_json(&self) -> Value {
        json!({
            "reps": self.reps,
            "rounds": self.rounds,
            "arm_order": self.arm_order,
            "ngl": self.ngl,
            "ubatch": self.ubatch,
            "threads": self.threads,
            "config_file": self.config_file,
            "tuning": {
                "hash": self.tuning_hash,
                "match_key": self.tuning_match_key,
            },
            "set_overrides": self.set_overrides,
            "infr_tune": self.infr_tune,
            "warmup_work_secs": WARMUP_WORK_SECS,
            "max_run_reps": MAX_RUN_REPS,
            "drift_max": DRIFT_MAX,
            "slow_rep_share": SLOW_REP_SHARE,
            "depth_note": self.depth_note,
        })
    }
}

/// One model's placement/provenance summary for the `### Runs` block.
#[derive(Debug, Clone, PartialEq)]
pub struct ModelSummary {
    pub model: String,
    pub quant: String,
    pub n_ctx_train: Option<usize>,
    pub infr: Option<Value>,
    pub llama_cpp: Option<Value>,
    pub rep_pauses_ms: Vec<(String, Option<f64>)>,
    pub cell_loads: Vec<f64>,
}

/// Inputs required to build a [`RunInfo`] (real probes in production, injected in tests).
#[derive(Debug, Clone)]
pub struct RunProbe {
    pub start_utc: String,
    pub start_load: Option<f64>,
    pub command: Vec<String>,
    pub host: RunHost,
    pub fork: Option<String>,
    pub checkout_commit: Option<String>,
    pub gatr_perf_what: Option<String>,
    pub config_file: Option<String>,
    pub tuning_hash: Option<String>,
    pub tuning_match_key: Option<String>,
    pub set_overrides: Vec<String>,
    pub infr_tune: Vec<String>,
    pub utc_reader: fn() -> String,
    pub load_reader: fn() -> Option<f64>,
}

fn read_utc_now() -> String {
    infr_plat::localtime::utc_basic(SystemTime::now()).unwrap_or_else(|_| NOT_RECORDED.to_string())
}

impl RunProbe {
    /// Collect live environment/host/git/gatr/tuning probes for a production `infr compare` run.
    pub fn collect(
        dev: &str,
        ngl: usize,
        llama_bench: &str,
        host_label: Option<&str>,
        cfg: &Config,
        overrides: &ConfigOverrides,
        globals: &[std::ffi::OsString],
    ) -> Self {
        let home = infr_plat::paths::home_dir();
        let raw_args: Vec<String> = std::env::args_os()
            .map(|a| a.to_string_lossy().into_owned())
            .collect();
        let command = redact_command(&raw_args, home.as_deref());
        let start_utc = read_utc_now();
        let start_load = infr_plat::load::load_1min();
        let host = RunHost::probe(host_label);
        let fork = detect_llama_fork(llama_bench, std::env::var_os("PATH").as_deref());
        let gatr_perf_what = probe_gatr_perf_live();
        let config_file = infr_core::config::file::discover(overrides.config_path.as_deref())
            .ok()
            .flatten()
            .map(|p| redact_home_path(&p.to_string_lossy(), home.as_deref()));
        let (tuning_hash, tuning_match_key) = probe_tuning_live(dev, ngl, globals);
        let set_overrides = redact_set_overrides(&overrides.sets, home.as_deref());
        let infr_tune = redact_infr_tune(cfg, home.as_deref());

        Self {
            start_utc,
            start_load,
            command,
            host,
            fork: fork.remote_url,
            checkout_commit: fork.commit,
            gatr_perf_what,
            config_file,
            tuning_hash,
            tuning_match_key,
            set_overrides,
            infr_tune,
            utc_reader: read_utc_now,
            load_reader: infr_plat::load::load_1min,
        }
    }
}

/// Complete self-describing metadata for one `infr compare` invocation.
#[derive(Debug, Clone)]
pub struct RunInfo {
    pub mode: CompareMode,
    pub complete: bool,
    pub infr_sha: String,
    pub infr_version: String,
    pub start_utc: String,
    pub end_utc: Option<String>,
    pub command: Vec<String>,
    pub requested_dev: String,
    pub infr_device: Option<InfrDeviceInfo>,
    pub llama_device: Option<LlamaDeviceInfo>,
    pub host: RunHost,
    pub llama: RunLlama,
    pub gatr_what: Option<String>,
    pub gatr_perf: Option<GatrPerfWindow>,
    pub settings: RunSettings,
    pub start_load: Option<f64>,
    pub end_load: Option<f64>,
    utc_reader: fn() -> String,
    load_reader: fn() -> Option<f64>,
}

impl RunInfo {
    #[expect(
        clippy::too_many_arguments,
        reason = "one parameter per run configuration axis"
    )]
    pub fn start(
        mode: CompareMode,
        infr_sha: &str,
        infr_version: &str,
        requested_dev: &str,
        ngl: usize,
        reps: usize,
        rounds: usize,
        arm_order: String,
        ubatch: usize,
        threads: usize,
        llama_bench: &str,
        llama_build_type: Option<&str>,
        probe: RunProbe,
    ) -> Self {
        Self {
            mode,
            complete: false,
            infr_sha: infr_sha.to_string(),
            infr_version: infr_version.to_string(),
            start_utc: probe.start_utc,
            end_utc: None,
            command: probe.command,
            requested_dev: requested_dev.to_string(),
            infr_device: None,
            llama_device: None,
            host: probe.host,
            llama: RunLlama {
                binary: file_name_any(llama_bench).to_string(),
                build_commit: None,
                build_number: None,
                fork: probe.fork,
                checkout_commit: probe.checkout_commit,
                checkout_matches_build: None,
                build_type: llama_build_type
                    .map(str::trim)
                    .filter(|s| !s.is_empty())
                    .map(str::to_string),
            },
            gatr_what: probe.gatr_perf_what,
            gatr_perf: None,
            settings: RunSettings {
                reps,
                rounds,
                arm_order,
                ngl,
                ubatch: (ubatch > 0).then_some(ubatch),
                threads: (threads > 0).then_some(threads),
                config_file: probe.config_file,
                tuning_hash: probe.tuning_hash,
                tuning_match_key: probe.tuning_match_key,
                set_overrides: probe.set_overrides,
                infr_tune: probe.infr_tune,
                depth_note: None,
            },
            start_load: probe.start_load,
            end_load: None,
            utc_reader: probe.utc_reader,
            load_reader: probe.load_reader,
        }
    }

    pub fn read_load(&self) -> Option<f64> {
        (self.load_reader)()
    }

    /// Record the resolved device from an `infr bench --json` row, keeping the first valid one.
    pub fn observe_infr_row(&mut self, row: &Value) {
        if self.infr_device.is_none()
            && let Some(dev) = row.get("device").and_then(InfrDeviceInfo::from_json)
        {
            self.infr_device = Some(dev);
        }
    }

    /// Record the resolved device directly from a [`infr_llama::BenchDevice`].
    pub fn observe_infr_device(&mut self, dev: &infr_llama::BenchDevice) {
        if self.infr_device.is_none() {
            self.infr_device = Some(InfrDeviceInfo {
                index: dev.index.map(|i| i as u64),
                name: dev.name.clone(),
                vendor: dev.vendor.clone(),
                backend: Some(dev.backend.to_string()),
                driver_name: dev.driver_name.clone(),
                driver_version: dev.driver_version.clone(),
            });
        }
    }

    /// Record device and build fields from a `llama-bench -o json` row, keeping the first valid one.
    pub fn observe_llama_row(&mut self, row: &Value) {
        if self.llama_device.is_none() {
            self.llama_device = LlamaDeviceInfo::from_json(row);
        }
        if self.llama.build_commit.is_none() {
            self.llama.build_commit = row
                .get("build_commit")
                .and_then(Value::as_str)
                .map(str::trim)
                .filter(|s| !s.is_empty())
                .map(str::to_string);
            self.llama.checkout_matches_build = commits_match(
                self.llama.checkout_commit.as_deref(),
                self.llama.build_commit.as_deref(),
            );
        }
        if self.llama.build_number.is_none() {
            self.llama.build_number = row.get("build_number").and_then(Value::as_u64);
        }
    }

    /// Close the run record at the end of execution with the closing timestamp, end load, and
    /// completion state.
    pub fn close(&mut self, complete: bool, depth_note: Option<&str>) {
        self.complete = complete;
        self.settings.depth_note = depth_note.map(str::to_string);
        let end_utc = (self.utc_reader)();
        if let Some(what) = &self.gatr_what {
            self.gatr_perf = Some(GatrPerfWindow {
                what: what.clone(),
                start_utc: self.start_utc.clone(),
                end_utc: end_utc.clone(),
            });
        }
        self.end_utc = Some(end_utc);
        self.end_load = (self.load_reader)();
    }

    /// Device tag used for `--out-dir` filenames: resolved device name, or `"cpu"` for CPU, or
    /// `--dev` when no infr cell reported one.
    pub fn device_tag(&self) -> &str {
        match &self.infr_device {
            Some(d) => match d.name.as_deref() {
                Some(name) if !name.trim().is_empty() => name,
                _ if d.backend.as_deref() == Some("CPU") => "cpu",
                _ => &self.requested_dev,
            },
            None => &self.requested_dev,
        }
    }

    pub fn to_json(&self) -> Value {
        json!({
            "mode": self.mode.as_str(),
            "complete": self.complete,
            "infr": {
                "sha": self.infr_sha,
                "version": self.infr_version,
            },
            "when": {
                "start_utc": self.start_utc,
                "end_utc": self.end_utc,
            },
            "command": self.command,
            "device": {
                "requested": self.requested_dev,
                "infr": self.infr_device.as_ref().map(InfrDeviceInfo::to_json),
                "llama_cpp": self.llama_device.as_ref().map(LlamaDeviceInfo::to_json),
            },
            "host": self.host.to_json(),
            "llama_cpp": self.llama.to_json(),
            "gatr_perf": self.gatr_perf.as_ref().map(GatrPerfWindow::to_json),
            "settings": self.settings.to_json(),
            "load": {
                "start_1min": self.start_load,
                "end_1min": self.end_load,
            },
        })
    }

    /// Format the `### Runs` provenance list (run key `1`) matching `docs/perf/README.md`.
    pub fn render_md_runs(&self, models: &[ModelSummary]) -> Vec<String> {
        let date = format_utc_date(&self.start_utc);
        let end_utc = self.end_utc.as_deref().unwrap_or(NOT_RECORDED);
        let mut lines = vec![
            String::new(),
            "### Runs".to_string(),
            String::new(),
            format!(
                "- **Run 1 — {date} ({}–{end_utc}), `{}`**",
                self.start_utc,
                self.mode.as_str()
            ),
        ];

        let infr_place = summarize_infr_placement(models);
        lines.push(format!(
            "  - infr: `{}` (v{}), {infr_place}",
            self.infr_sha, self.infr_version
        ));

        let llama_place = summarize_llama_placement(models);
        let build_commit = display_or_not_recorded(self.llama.build_commit.as_deref());
        let build_number = self
            .llama
            .build_number
            .map_or_else(|| NOT_RECORDED.to_string(), |n| n.to_string());
        let fork = match (
            &self.llama.fork,
            self.llama.checkout_matches_build,
            &self.llama.checkout_commit,
        ) {
            (Some(url), Some(false), Some(co)) => {
                format!("{url} (checkout `{co}` differs from build_commit)")
            }
            (Some(url), _, _) => url.clone(),
            (None, _, _) => NOT_RECORDED.to_string(),
        };
        let build_type = display_or_not_recorded(self.llama.build_type.as_deref());
        lines.push(format!(
            "  - llama.cpp: binary `{}`, build_commit `{build_commit}`, build `{build_number}`, \
             fork `{fork}`, build type `{build_type}`, {llama_place}",
            self.llama.binary
        ));

        lines.push(format!("  - Device: {}", self.format_device_line()));
        lines.push(format!("  - Host: {}", self.format_host_line()));
        lines.push(format!("  - Command: `{}`", self.command.join(" ")));
        lines.push(format!(
            "  - Arm order: {}, reps `-r {}` ({} round(s) per cell)",
            self.settings.arm_order, self.settings.reps, self.settings.rounds
        ));
        lines.push(format!("  - Settings: {}", self.format_settings_line()));
        let gatr_line = match &self.gatr_perf {
            Some(g) => format!("`{}` ({}–{})", g.what, g.start_utc, g.end_utc),
            None => NOT_RECORDED.to_string(),
        };
        lines.push(format!("  - gatr perf: {gatr_line}"));
        lines.push(format!("  - Load: {}", self.format_load_line(models)));

        if let Some(pauses) = summarize_rep_pauses(models) {
            lines.push(format!("  - Rep pauses (ms): {pauses}"));
        }
        if !models.is_empty() {
            let model_notes: Vec<String> = models
                .iter()
                .map(|m| match m.n_ctx_train {
                    Some(ctx) => format!("`{} {}` (trained context {ctx})", m.model, m.quant),
                    None => format!("`{} {}`", m.model, m.quant),
                })
                .collect();
            lines.push(format!("  - Models: {}", model_notes.join(", ")));
        }
        lines
    }

    fn format_device_line(&self) -> String {
        let infr_part = match &self.infr_device {
            Some(d) => {
                let backend = display_or_not_recorded(d.backend.as_deref());
                let name = display_or_not_recorded(d.name.as_deref());
                let idx = d
                    .index
                    .map_or_else(|| NOT_RECORDED.to_string(), |i| i.to_string());
                let vendor = display_or_not_recorded(d.vendor.as_deref());
                let drv_name = display_or_not_recorded(d.driver_name.as_deref());
                let drv_ver = display_or_not_recorded(d.driver_version.as_deref());
                format!(
                    "infr {backend} (name `{name}`, index {idx}, vendor `{vendor}`, driver `{drv_name}` `{drv_ver}`)"
                )
            }
            None => format!("infr `{}` (device {NOT_RECORDED})", self.requested_dev),
        };
        let llama_part = match &self.llama_device {
            Some(l) => format!(
                "llama.cpp gpu_info `{}`, backends `{}`, cpu_info `{}`",
                display_or_not_recorded(l.gpu_info.as_deref()),
                display_or_not_recorded(l.backends.as_deref()),
                display_or_not_recorded(l.cpu_info.as_deref()),
            ),
            None => format!("llama.cpp {NOT_RECORDED}"),
        };
        format!("{infr_part}; {llama_part}")
    }

    fn format_host_line(&self) -> String {
        let os = display_or_not_recorded(self.host.os.as_deref());
        let cpu = display_or_not_recorded(self.host.cpu.as_deref());
        let ram = self
            .host
            .ram_bytes
            .map_or_else(|| NOT_RECORDED.to_string(), format_ram_bytes);
        let base = format!("OS `{os}`, CPU `{cpu}`, RAM {ram}");
        match &self.host.label {
            Some(label) => format!("{base}, label `{label}`"),
            None => base,
        }
    }

    fn format_settings_line(&self) -> String {
        let ubatch = self
            .settings
            .ubatch
            .map_or_else(|| "tool-default".to_string(), |u| u.to_string());
        let threads = self
            .settings
            .threads
            .map_or_else(|| "tool-default".to_string(), |t| t.to_string());
        let config_file = self.settings.config_file.as_deref().unwrap_or("none");
        let tune_hash = display_or_not_recorded(self.settings.tuning_hash.as_deref());
        let tune_match = display_or_not_recorded(self.settings.tuning_match_key.as_deref());
        let sets = if self.settings.set_overrides.is_empty() {
            "none".to_string()
        } else {
            self.settings.set_overrides.join(", ")
        };
        let infr_tune = if self.settings.infr_tune.is_empty() {
            "none".to_string()
        } else {
            self.settings.infr_tune.join(", ")
        };
        format!(
            "ubatch flag `{ubatch}`, threads `{threads}`, config `{config_file}`, \
             tuning hash `{tune_hash}`, match `{tune_match}`, `--set` `{sets}`, \
             `INFR_TUNE` `{infr_tune}`"
        )
    }

    fn format_load_line(&self, models: &[ModelSummary]) -> String {
        let start = format_load_1min(self.start_load);
        let end = format_load_1min(self.end_load);
        let mut all_loads: Vec<f64> = models
            .iter()
            .flat_map(|m| m.cell_loads.iter().copied())
            .collect();
        if let Some(l) = self.start_load {
            all_loads.push(l);
        }
        if let Some(l) = self.end_load {
            all_loads.push(l);
        }
        let range = if all_loads.is_empty() {
            NOT_RECORDED.to_string()
        } else {
            let lo = all_loads.iter().copied().fold(f64::INFINITY, f64::min);
            let hi = all_loads.iter().copied().fold(f64::NEG_INFINITY, f64::max);
            format!("{lo:.2}–{hi:.2}")
        };
        format!("start {start}, end {end}, range {range}")
    }
}

fn format_utc_date(utc_basic: &str) -> String {
    let bytes = utc_basic.as_bytes();
    if bytes.len() >= 8 && bytes[..8].iter().all(u8::is_ascii_digit) {
        format!(
            "{}-{}-{}",
            &utc_basic[..4],
            &utc_basic[4..6],
            &utc_basic[6..8]
        )
    } else {
        NOT_RECORDED.to_string()
    }
}

fn format_ram_bytes(bytes: u64) -> String {
    const GIB: f64 = (1024 * 1024 * 1024) as f64;
    const MIB: f64 = (1024 * 1024) as f64;
    if bytes >= 1024 * 1024 * 1024 {
        format!("{:.1} GiB ({bytes} B)", bytes as f64 / GIB)
    } else {
        format!("{:.1} MiB ({bytes} B)", bytes as f64 / MIB)
    }
}

fn json_field_str(obj: Option<&Value>, key: &str) -> String {
    obj.and_then(|v| v.get(key))
        .filter(|v| !v.is_null())
        .map_or_else(
            || NOT_RECORDED.to_string(),
            |v| v.to_string().trim_matches('"').to_string(),
        )
}

fn summarize_infr_placement(models: &[ModelSummary]) -> String {
    let items: Vec<String> = models
        .iter()
        .filter_map(|m| m.infr.as_ref())
        .map(|v| {
            format!(
                "ubatch {} (pinned: {}), KV {}/{}",
                json_field_str(Some(v), "ubatch"),
                json_field_str(Some(v), "ubatch_pinned"),
                json_field_str(Some(v), "kv_k"),
                json_field_str(Some(v), "kv_v"),
            )
        })
        .collect();
    if items.is_empty() {
        return format!("ubatch {NOT_RECORDED}, KV {NOT_RECORDED}");
    }
    let first = &items[0];
    if items.iter().all(|s| s == first) {
        first.clone()
    } else {
        models
            .iter()
            .filter_map(|m| m.infr.as_ref().map(|v| (m, v)))
            .map(|(m, v)| {
                format!(
                    "{}: ubatch {}, KV {}/{}",
                    m.model,
                    json_field_str(Some(v), "ubatch"),
                    json_field_str(Some(v), "kv_k"),
                    json_field_str(Some(v), "kv_v"),
                )
            })
            .collect::<Vec<_>>()
            .join("; ")
    }
}

fn summarize_llama_placement(models: &[ModelSummary]) -> String {
    let items: Vec<String> = models
        .iter()
        .filter_map(|m| m.llama_cpp.as_ref())
        .map(|v| {
            format!(
                "ubatch {}, KV {}/{}",
                json_field_str(Some(v), "ubatch"),
                json_field_str(Some(v), "type_k"),
                json_field_str(Some(v), "type_v"),
            )
        })
        .collect();
    if items.is_empty() {
        return format!("ubatch {NOT_RECORDED}, KV {NOT_RECORDED}");
    }
    let first = &items[0];
    if items.iter().all(|s| s == first) {
        first.clone()
    } else {
        models
            .iter()
            .filter_map(|m| m.llama_cpp.as_ref().map(|v| (m, v)))
            .map(|(m, v)| {
                format!(
                    "{}: ubatch {}, KV {}/{}",
                    m.model,
                    json_field_str(Some(v), "ubatch"),
                    json_field_str(Some(v), "type_k"),
                    json_field_str(Some(v), "type_v"),
                )
            })
            .collect::<Vec<_>>()
            .join("; ")
    }
}

fn summarize_rep_pauses(models: &[ModelSummary]) -> Option<String> {
    let parts: Vec<String> = models
        .iter()
        .filter(|m| !m.rep_pauses_ms.is_empty())
        .map(|m| {
            let cells: Vec<String> = m
                .rep_pauses_ms
                .iter()
                .map(|(shape, ms)| match ms {
                    Some(v) => format!("{shape} {v:.1}"),
                    None => format!("{shape} not read"),
                })
                .collect();
            format!("{} ({})", m.model, cells.join(", "))
        })
        .collect();
    (!parts.is_empty()).then(|| parts.join("; "))
}

// ---------------------------------------------------------------------------
// Redaction
// ---------------------------------------------------------------------------

/// Last non-empty path component across both `/` and `\` separators.
pub fn file_name_any(path: &str) -> &str {
    path.rsplit(['/', '\\'])
        .find(|s| !s.is_empty())
        .unwrap_or(path)
}

/// Replace `home` prefix in `path` with `~`.
pub fn redact_home_path(path: &str, home: Option<&Path>) -> String {
    let Some(home) = home else {
        return path.to_string();
    };
    let home_str = home.to_string_lossy();
    let home_norm = home_str.trim_end_matches(['/', '\\']);
    if home_norm.is_empty() {
        return path.to_string();
    }
    if path == home_norm {
        return "~".to_string();
    }
    if let Some(rest) = path.strip_prefix(home_norm)
        && (rest.starts_with('/') || rest.starts_with('\\'))
    {
        return format!("~{rest}");
    }
    // Also handle forward-slash vs backslash variant on Windows.
    let home_slash = home_norm.replace('\\', "/");
    let path_slash = path.replace('\\', "/");
    if path_slash == home_slash {
        return "~".to_string();
    }
    if let Some(rest) = path_slash.strip_prefix(&home_slash)
        && rest.starts_with('/')
    {
        return format!("~{rest}");
    }
    path.to_string()
}

/// Extract `(org, repo)` from a Hugging Face hub cache path containing `models--<org>--<repo>`.
fn hf_cache_repo(raw: &str) -> Option<(String, String)> {
    for comp in raw.split(['/', '\\']) {
        if let Some(rest) = comp.strip_prefix("models--")
            && let Some((org, repo)) = rest.split_once("--")
            && !org.is_empty()
            && !repo.is_empty()
        {
            return Some((org.to_string(), repo.to_string()));
        }
    }
    None
}

/// Redact a model argument: `repo:quant` for HF refs and HF cache paths, or the file name when
/// given as a path outside the HF cache.
pub fn redact_model_arg(arg: &str, home: Option<&Path>) -> String {
    if let Some((org, repo)) = hf_cache_repo(arg) {
        let fname = file_name_any(arg);
        if fname.to_ascii_lowercase().ends_with(".gguf") {
            let (_, quant) = split_model_name(fname);
            if quant != "-" {
                return format!("{org}/{repo}:{quant}");
            }
        }
        return format!("{org}/{repo}");
    }
    // Treat explicit Windows drive paths or backslash paths as paths on any host OS.
    let looks_windows_path = arg.contains('\\')
        || (arg.len() >= 3 && arg.as_bytes()[0].is_ascii_alphabetic() && arg.as_bytes()[1] == b':');
    if looks_windows_path {
        return file_name_any(arg).to_string();
    }
    match infr_hub::ModelRef::parse(arg) {
        Ok(infr_hub::ModelRef::Repo {
            repo,
            sel: Some(sel),
        }) => format!("{repo}:{sel}"),
        Ok(infr_hub::ModelRef::Repo { repo, sel: None }) => repo,
        Ok(infr_hub::ModelRef::Path(_)) | Err(_) => {
            let fname = file_name_any(arg);
            if fname.is_empty() {
                redact_home_path(arg, home)
            } else {
                fname.to_string()
            }
        }
    }
}

/// Redact one `--set key=value` entry: secret keys keep only the key; others redact home paths
/// inside the value.
pub fn redact_set_entry(entry: &str, home: Option<&Path>) -> String {
    let Some((key, val)) = entry.split_once('=') else {
        return entry.trim().to_string();
    };
    let key = key.trim();
    if SECRET_KEYS.contains(&key) {
        key.to_string()
    } else {
        format!("{key}={}", redact_home_path(val, home))
    }
}

pub fn redact_set_overrides(sets: &[String], home: Option<&Path>) -> Vec<String> {
    sets.iter().map(|s| redact_set_entry(s, home)).collect()
}

pub fn redact_infr_tune(cfg: &Config, home: Option<&Path>) -> Vec<String> {
    cfg.kernels
        .vulkan
        .tune
        .entries
        .iter()
        .filter(|e| e.level == TuneLevel::Env)
        .map(|e| {
            let key = e.key.trim();
            if SECRET_KEYS.contains(&key) {
                key.to_string()
            } else {
                format!("{key}={}", redact_home_path(&e.value, home))
            }
        })
        .collect()
}

/// Redact the full CLI `argv`: binary file names, home directory -> `~`, models ->
/// `repo:quant` or file name, `--set` secret keys with value left out.
pub fn redact_command(args: &[String], home: Option<&Path>) -> Vec<String> {
    if args.is_empty() {
        return Vec::new();
    }
    let mut out = Vec::with_capacity(args.len());
    out.push(file_name_any(&args[0]).to_string());

    let mut i = 1usize;
    let mut after_double_dash = false;
    // Track whether the subcommand token ("compare") was seen, because positional args after
    // `compare` are model references.
    let mut seen_subcommand = false;

    while i < args.len() {
        let arg = &args[i];
        if after_double_dash {
            out.push(redact_model_arg(arg, home));
            i += 1;
            continue;
        }
        if arg == "--" {
            out.push(arg.clone());
            after_double_dash = true;
            i += 1;
            continue;
        }
        if let Some((flag, val)) = arg.split_once('=')
            && flag.starts_with('-')
        {
            let redacted = match flag {
                "--llama-bench" => file_name_any(val).to_string(),
                "--set" => redact_set_entry(val, home),
                _ => redact_home_path(val, home),
            };
            out.push(format!("{flag}={redacted}"));
            i += 1;
            continue;
        }
        if matches!(
            arg.as_str(),
            "--config"
                | "--out-dir"
                | "--json-out"
                | "--llama-bench"
                | "--set"
                | "--ctx"
                | "--gen"
                | "--turn"
                | "--sweep-depth"
                | "--dev"
                | "--n-gpu-layers"
                | "--ngl"
                | "--threads"
                | "-t"
                | "--reps"
                | "-r"
                | "--ubatch-size"
                | "-u"
                | "--format"
                | "--host-label"
                | "--llama-build-type"
        ) {
            out.push(arg.clone());
            if let Some(val) = args.get(i + 1) {
                let redacted = match arg.as_str() {
                    "--llama-bench" => file_name_any(val).to_string(),
                    "--set" => redact_set_entry(val, home),
                    _ => redact_home_path(val, home),
                };
                out.push(redacted);
                i += 2;
            } else {
                i += 1;
            }
            continue;
        }
        if arg.starts_with('-') {
            out.push(arg.clone());
            i += 1;
            continue;
        }
        if !seen_subcommand && arg == "compare" {
            seen_subcommand = true;
            out.push(arg.clone());
        } else {
            out.push(redact_model_arg(arg, home));
        }
        i += 1;
    }
    out
}

// ---------------------------------------------------------------------------
// Probes: llama.cpp git fork, gatr perf, tuning report
// ---------------------------------------------------------------------------

#[derive(Debug, Clone, PartialEq, Eq, Default)]
pub(super) struct ForkProbe {
    pub remote_url: Option<String>,
    pub commit: Option<String>,
}

/// Strip userinfo/credentials from a remote URL while preserving host/path (and keeping
/// `git@host:repo` SCP-style without a password).
pub fn redact_url_credentials(url: &str) -> String {
    if let Some(scheme_end) = url.find("://") {
        let after_scheme = &url[scheme_end + 3..];
        let auth_end = after_scheme
            .find(['/', '?', '#'])
            .unwrap_or(after_scheme.len());
        let authority = &after_scheme[..auth_end];
        if let Some(at) = authority.rfind('@') {
            return format!("{}{}", &url[..scheme_end + 3], &after_scheme[at + 1..]);
        }
        return url.to_string();
    }
    // SCP-style: `user:pass@host:repo` -> `user@host:repo` (keep bare `git@host:repo`).
    if let Some(at) = url.find('@')
        && !url[..at].contains('/')
        && url[at..].contains(':')
        && let Some(pass_colon) = url[..at].find(':')
    {
        return format!("{}{}", &url[..pass_colon], &url[at..]);
    }
    url.to_string()
}

/// Check whether a git checkout commit matches `llama-bench`'s `build_commit` (prefix or full).
pub fn commits_match(checkout: Option<&str>, build: Option<&str>) -> Option<bool> {
    let co = checkout?.trim();
    let bc = build?.trim();
    if co.is_empty() || bc.is_empty() || bc == "unknown" {
        return None;
    }
    let min_prefix = co.len().min(bc.len());
    if min_prefix < 4 {
        return None;
    }
    Some(co.eq_ignore_ascii_case(bc) || co.starts_with(bc) || bc.starts_with(co))
}

/// Resolve `llama_bench` on disk (searching `PATH` when given by bare name), canonicalize
/// symlinks, and read its git remote and commit if it sits inside a git checkout.
pub(super) fn detect_llama_fork(
    llama_bench: &str,
    path_var: Option<&std::ffi::OsStr>,
) -> ForkProbe {
    let Some(bin_path) = resolve_binary_path(llama_bench, path_var) else {
        return ForkProbe::default();
    };
    let resolved = std::fs::canonicalize(&bin_path).unwrap_or(bin_path);
    let Some(dir) = resolved.parent() else {
        return ForkProbe::default();
    };
    detect_fork_in_dir(dir, run_git)
}

pub(super) fn resolve_binary_path(
    bin: &str,
    path_var: Option<&std::ffi::OsStr>,
) -> Option<PathBuf> {
    if bin.trim().is_empty() {
        return None;
    }
    let p = Path::new(bin);
    if p.components().count() > 1 || p.is_absolute() {
        if p.is_file() {
            return Some(p.to_path_buf());
        }
        #[cfg(windows)]
        if p.extension().is_none() {
            let exe = p.with_extension("exe");
            if exe.is_file() {
                return Some(exe);
            }
        }
        return None;
    }
    let path_var = path_var?;
    for dir in std::env::split_paths(path_var) {
        let cand = dir.join(bin);
        if cand.is_file() {
            return Some(cand);
        }
        #[cfg(windows)]
        if p.extension().is_none() {
            let exe = dir.join(format!("{bin}.exe"));
            if exe.is_file() {
                return Some(exe);
            }
        }
    }
    None
}

fn run_git(dir: &Path, args: &[&str]) -> Option<String> {
    let mut cmd = std::process::Command::new("git");
    cmd.arg("-C").arg(dir).args(args);
    infr_plat::proc::headless(&mut cmd);
    let out = cmd.output().ok()?;
    out.status
        .success()
        .then(|| String::from_utf8_lossy(&out.stdout).trim().to_string())
        .filter(|s| !s.is_empty())
}

pub(super) fn detect_fork_in_dir(
    dir: &Path,
    mut git: impl FnMut(&Path, &[&str]) -> Option<String>,
) -> ForkProbe {
    if git(dir, &["rev-parse", "--show-toplevel"]).is_none() {
        return ForkProbe::default();
    }
    let remote = git(dir, &["remote", "get-url", "origin"]).or_else(|| {
        let first = git(dir, &["remote"])?;
        let name = first.lines().next()?.trim();
        (!name.is_empty())
            .then(|| git(dir, &["remote", "get-url", name]))
            .flatten()
    });
    let commit = git(dir, &["rev-parse", "--short=9", "HEAD"]);
    ForkProbe {
        remote_url: remote.map(|u| redact_url_credentials(&u)),
        commit,
    }
}

fn probe_gatr_perf_live() -> Option<String> {
    let perf_id = std::env::var("GATR_PERF_ID").ok()?;
    probe_gatr_perf_with(&perf_id, || {
        let mut cmd = std::process::Command::new("gatr");
        cmd.args(["status", "--json"]);
        infr_plat::proc::headless(&mut cmd);
        let out = cmd.output().ok()?;
        out.status
            .success()
            .then(|| String::from_utf8_lossy(&out.stdout).into_owned())
    })
}

/// Match `GATR_PERF_ID` against `gatr status --json`'s `perf.record.id` and return `what` alone
/// (never `host`, `cwd`, or `command`).
pub fn probe_gatr_perf_with(
    perf_id: &str,
    read_status: impl FnOnce() -> Option<String>,
) -> Option<String> {
    let perf_id = perf_id.trim();
    if perf_id.is_empty() {
        return None;
    }
    let raw = read_status()?;
    let doc: Value = serde_json::from_str(&raw).ok()?;
    let record = doc.get("perf")?.get("record")?.as_object()?;
    let id = record.get("id")?.as_str()?.trim();
    if id != perf_id {
        return None;
    }
    let what = record
        .get("what")
        .and_then(Value::as_str)
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .unwrap_or(NOT_RECORDED);
    Some(what.to_string())
}

fn probe_tuning_live(
    dev: &str,
    ngl: usize,
    globals: &[std::ffi::OsString],
) -> (Option<String>, Option<String>) {
    if ngl == 0 {
        return (None, None);
    }
    let infr_dev = super::compare_infr_dev(dev);
    if infr_dev.eq_ignore_ascii_case("cpu") || infr_dev.eq_ignore_ascii_case("metal") {
        return (None, None);
    }
    let Ok(exe) = std::env::current_exe() else {
        return (None, None);
    };
    let mut cmd = std::process::Command::new(exe);
    cmd.args(globals);
    cmd.args(["tune", "show", "--json", "--dev", infr_dev]);
    infr_plat::proc::headless(&mut cmd);
    let Ok(out) = cmd.output() else {
        return (None, None);
    };
    if !out.status.success() {
        return (None, None);
    }
    parse_tune_show_json(&out.stdout)
}

pub fn parse_tune_show_json(stdout: &[u8]) -> (Option<String>, Option<String>) {
    let Ok(doc) = serde_json::from_slice::<Value>(stdout) else {
        return (None, None);
    };
    let hash = doc
        .get("hash")
        .and_then(Value::as_str)
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .map(str::to_string);
    let match_key = doc
        .get("match")
        .and_then(Value::as_str)
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .map(str::to_string);
    (hash, match_key)
}

#[cfg(test)]
#[path = "record_tests.rs"]
mod tests;
