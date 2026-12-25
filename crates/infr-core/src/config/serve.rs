//! The `infr serve` process settings and `[serve.models.<id>]` declarations.

use std::collections::BTreeMap;

use super::{
    SetPathError,
    partial::{ConfigValue, cfg_struct},
};
use crate::SizeSpec;

/// Per-model configuration under `[serve.models.<id>]` (config file and `--set` only; no `INFR_*`
/// environment twin).
#[derive(Debug, Clone, Default, PartialEq)]
pub struct ServeModelCfg {
    /// Model reference in `infr serve`'s grammar (local GGUF/directory path or `org/repo[:quant]`).
    /// Required when a `[serve.models.<id>]` table is defined.
    pub path: String,
    /// Target device in `device.dev`'s grammar (e.g. `Vulkan0`, `cpu`, `metal`). `None` = automatic.
    pub dev: Option<String>,
    /// Context length per slot (shared size grammar). `None` falls back to `device.ctx`.
    pub ctx: Option<SizeSpec>,
    /// Concurrent generation slots for this model. `None` falls back to `--parallel` / `1`.
    pub parallel: Option<usize>,
    /// Device memory share for this model (shared size grammar). `None` = whole device (never
    /// co-resident).
    pub vram: Option<SizeSpec>,
    /// Smallest device share this model may be demoted to (shared size grammar). `None` = park
    /// rather than demote.
    pub min_vram: Option<SizeSpec>,
    /// Never demote or park this model when `true`. `None` defaults to `false` (or `true` for a
    /// single-model server).
    pub pin: Option<bool>,
    /// Eviction priority: higher values are demoted or parked later (default `0`).
    pub priority: i32,
    /// Park after this many seconds unused (`0`, the default, means never park for idleness).
    pub idle_secs: u64,
}

/// Sparse per-field patch recorded by `set_below` so higher-precedence layers (`--set` over
/// `infr.toml`) override only the fields they explicitly specify.
#[derive(Debug, Clone, Default, PartialEq)]
struct ServeModelPatch {
    path: Option<String>,
    dev: Option<Option<String>>,
    ctx: Option<Option<SizeSpec>>,
    parallel: Option<Option<usize>>,
    vram: Option<Option<SizeSpec>>,
    min_vram: Option<Option<SizeSpec>>,
    pin: Option<Option<bool>>,
    priority: Option<i32>,
    idle_secs: Option<u64>,
}

impl ServeModelPatch {
    fn apply_to(&self, dst: &mut ServeModelCfg) {
        if let Some(v) = &self.path {
            dst.path.clone_from(v);
        }
        if let Some(v) = &self.dev {
            dst.dev.clone_from(v);
        }
        if let Some(v) = self.ctx {
            dst.ctx = v;
        }
        if let Some(v) = self.parallel {
            dst.parallel = v;
        }
        if let Some(v) = self.vram {
            dst.vram = v;
        }
        if let Some(v) = self.min_vram {
            dst.min_vram = v;
        }
        if let Some(v) = self.pin {
            dst.pin = v;
        }
        if let Some(v) = self.priority {
            dst.priority = v;
        }
        if let Some(v) = self.idle_secs {
            dst.idle_secs = v;
        }
    }

    fn merge(&mut self, other: Self) {
        if let Some(v) = other.path {
            self.path = Some(v);
        }
        if let Some(v) = other.dev {
            self.dev = Some(v);
        }
        if let Some(v) = other.ctx {
            self.ctx = Some(v);
        }
        if let Some(v) = other.parallel {
            self.parallel = Some(v);
        }
        if let Some(v) = other.vram {
            self.vram = Some(v);
        }
        if let Some(v) = other.min_vram {
            self.min_vram = Some(v);
        }
        if let Some(v) = other.pin {
            self.pin = Some(v);
        }
        if let Some(v) = other.priority {
            self.priority = Some(v);
        }
        if let Some(v) = other.idle_secs {
            self.idle_secs = Some(v);
        }
    }
}

/// The `serve.models` open map: `[serve.models.<id>]` declarations keyed by wire model id,
/// reachable via TOML tables and `--set serve.models.<id>.<field>=<value>`.
#[derive(Debug, Clone, Default)]
pub struct ServeModelMap {
    models: BTreeMap<String, ServeModelCfg>,
    patches: BTreeMap<String, ServeModelPatch>,
}

impl PartialEq for ServeModelMap {
    fn eq(&self, other: &Self) -> bool {
        self.models == other.models
    }
}

impl ServeModelMap {
    /// Whether no models are declared under `[serve.models]`.
    pub fn is_empty(&self) -> bool {
        self.models.is_empty()
    }

    /// Number of declared models.
    pub fn len(&self) -> usize {
        self.models.len()
    }

    /// Look up one declared model by id.
    pub fn get(&self, id: &str) -> Option<&ServeModelCfg> {
        self.models.get(id)
    }

    /// Iterate over declared `(id, cfg)` pairs in deterministic sorted order.
    pub fn iter(&self) -> impl Iterator<Item = (&str, &ServeModelCfg)> {
        self.models.iter().map(|(k, v)| (k.as_str(), v))
    }

    /// Declared model ids in deterministic sorted order.
    pub fn keys(&self) -> impl Iterator<Item = &str> {
        self.models.keys().map(String::as_str)
    }

    /// Insert or replace a model declaration programmatically (primarily for tests and embedders).
    pub fn insert(&mut self, id: impl Into<String>, cfg: ServeModelCfg) {
        let id = id.into();
        self.patches.remove(&id);
        self.models.insert(id, cfg);
    }

    /// Validate all declared model entries: every declared table must have a non-empty `path`,
    /// `parallel` (if set) must be positive, and `min_vram` must not exceed `vram` when both are
    /// specified in the same unit.
    ///
    /// # Errors
    ///
    /// Returns a human-readable message naming the offending model id and field.
    pub fn validate(&self) -> Result<(), String> {
        for (id, cfg) in &self.models {
            if cfg.path.trim().is_empty() {
                return Err(format!(
                    "serve.models.{id}.path is required when `[serve.models.{id}]` is defined"
                ));
            }
            if cfg.parallel == Some(0) {
                return Err(format!(
                    "serve.models.{id}.parallel must be at least 1 (got 0)"
                ));
            }
            match (cfg.vram, cfg.min_vram) {
                (Some(SizeSpec::Bytes(vram)), Some(SizeSpec::Bytes(min_vram)))
                    if min_vram > vram =>
                {
                    return Err(format!(
                        "serve.models.{id}.min_vram ({min_vram} bytes) exceeds vram ({vram} bytes)"
                    ));
                }
                (Some(SizeSpec::Percent(vram)), Some(SizeSpec::Percent(min_vram)))
                    if min_vram > vram =>
                {
                    return Err(format!(
                        "serve.models.{id}.min_vram ({:.1}%) exceeds vram ({:.1}%)",
                        min_vram * 100.0,
                        vram * 100.0,
                    ));
                }
                _ => {}
            }
        }
        Ok(())
    }
}

impl ConfigValue for ServeModelMap {
    fn parse_set(_raw: &str) -> Result<Self, String> {
        Err("specify a model field as `serve.models.<id>.<field>=<value>`".to_string())
    }

    fn to_display(&self) -> String {
        if self.models.is_empty() {
            "none".to_string()
        } else {
            self.models.keys().cloned().collect::<Vec<_>>().join(",")
        }
    }

    fn set_below(slot: &mut Option<Self>, rest: &str, raw: &str) -> Result<(), SetPathError> {
        let Some((id, field)) = rest.rsplit_once('.') else {
            return Err(SetPathError::Unknown);
        };
        let id = id.trim();
        if id.is_empty() {
            return Err(SetPathError::Value("model id cannot be empty".to_string()));
        }

        let mut patch = ServeModelPatch::default();
        match field {
            "path" => {
                let trimmed = raw.trim();
                if trimmed.is_empty() {
                    return Err(SetPathError::Value(format!(
                        "`serve.models.{id}.path` cannot be empty"
                    )));
                }
                patch.path = Some(trimmed.to_string());
            }
            "dev" => {
                let v = Option::<String>::parse_set(raw)
                    .map_err(SetPathError::Value)?
                    .map(|s| s.trim().to_string())
                    .filter(|s| !s.is_empty());
                patch.dev = Some(v);
            }
            "ctx" => {
                let v = Option::<SizeSpec>::parse_set(raw).map_err(SetPathError::Value)?;
                patch.ctx = Some(v);
            }
            "parallel" => {
                let v = Option::<usize>::parse_set(raw).map_err(SetPathError::Value)?;
                if v == Some(0) {
                    return Err(SetPathError::Value(
                        "expected a positive slot count (got 0)".to_string(),
                    ));
                }
                patch.parallel = Some(v);
            }
            "vram" => {
                let v = Option::<SizeSpec>::parse_set(raw).map_err(SetPathError::Value)?;
                patch.vram = Some(v);
            }
            "min_vram" => {
                let v = Option::<SizeSpec>::parse_set(raw).map_err(SetPathError::Value)?;
                patch.min_vram = Some(v);
            }
            "pin" => {
                let v = Option::<bool>::parse_set(raw).map_err(SetPathError::Value)?;
                patch.pin = Some(v);
            }
            "priority" => {
                let v = i32::parse_set(raw).map_err(SetPathError::Value)?;
                patch.priority = Some(v);
            }
            "idle_secs" => {
                let v = u64::parse_set(raw).map_err(SetPathError::Value)?;
                patch.idle_secs = Some(v);
            }
            _ => return Err(SetPathError::Unknown),
        }

        let map = slot.get_or_insert_with(Self::default);
        let entry = map.models.entry(id.to_string()).or_default();
        patch.apply_to(entry);
        map.patches.entry(id.to_string()).or_default().merge(patch);
        Ok(())
    }

    fn fold(slot: &mut Option<Self>, other: Self) {
        let map = slot.get_or_insert_with(Self::default);
        for (id, other_cfg) in other.models {
            if let Some(patch) = other.patches.get(&id) {
                let entry = map.models.entry(id.clone()).or_default();
                patch.apply_to(entry);
                map.patches.entry(id).or_default().merge(patch.clone());
            } else {
                map.patches.remove(&id);
                map.models.insert(id, other_cfg);
            }
        }
    }
}

cfg_struct! {
    /// `infr serve` process-level knobs. Per-request sampling is NOT here — it stays on
    /// `RequestCtx`.
    ServeCfg / PartialServeCfg {
        /// `INFR_API_KEYS`: the keys the HTTP API accepts, as `Authorization: Bearer` or
        /// `x-api-key`, one per client (a "tenant"; see `prefix_cache_per_key`). In the
        /// environment and `--set` a comma-separated list, in the file a list. Unset, empty, or
        /// holding only empty entries means NO auth. An empty entry among others is dropped, not
        /// a key that matches an empty token. Entries are trimmed.
        api_keys: Option<Vec<String>> = None,
        /// `INFR_SERVE_PREFIX_CACHE_PER_KEY`: partition the KV prefix cache per API key, so a
        /// request reuses only a prefix cached by a request with the same key. Unset, the cache
        /// is partitioned when `api_keys` holds more than one key, and shared by every request
        /// with one key or none; set, it decides either way.
        ///
        /// Shared, a request that reuses a prefix is answered faster and reports it in
        /// `usage.prompt_tokens_details.cached_tokens`, so a client can tell whether another
        /// client's conversation starts with a prefix it guessed. That is no concern for one user
        /// or one trust domain, who can turn this off where several keys serve them. The price of
        /// partitioning is cross-client reuse: a system prompt several keys send is prefilled
        /// once per key, and the slots are shared between keys, so one key's cached prefixes
        /// compete with every other's. Turned on, it requires `api_keys`; the server refuses to
        /// start with it on and no key, since there is nothing to partition by.
        prefix_cache_per_key: Option<bool> = None,
        /// `INFR_SERVE_MAX_REPLY_TOKENS`: the most tokens one reply may be. `0` is refused in the
        /// environment; from the file or `--set` the server takes its default instead.
        max_reply_tokens: u32 = 131_072,
        /// `INFR_REQUEST_TIMEOUT_SECS`: per-request wall-clock deadline, in seconds. `0` (the
        /// default) means NO deadline.
        ///
        /// OFF by default on purpose. `max_reply_tokens` bounds a request in TOKENS, which is a
        /// budget the client asked for; this bounds it in TIME, which the client did not. A
        /// deadline that fires mid-generation truncates a legitimate long reply — a slow model
        /// answering a hard prompt looks exactly like a stuck one from out here — so shipping a
        /// default would silently cut off answers that work. It is the operator's explicit
        /// decision, made once they know their model's token rate and what a `--parallel` slot is
        /// worth to them.
        request_timeout_secs: u64 = 0,
        /// `INFR_SERVE_IDLE_EXIT_SECS`: exit after this many seconds with no request in flight
        /// and no generation still running. `0` (the default) never exits for idle.
        ///
        /// This is not [`Self::sse_keepalive_secs`] (`INFR_SERVE_SSE_KEEPALIVE_SECS`), which only
        /// writes an SSE comment so a proxy does not cut a quiet stream. Idle exit is how a
        /// socket-activated process gives the model back: the next connection starts it again.
        /// It does not set the process shutdown latch, so a request already running finishes.
        idle_exit_secs: u64 = 0,
        /// `INFR_SERVE_STATS_SECS`: how often `infr serve` logs its throughput line, in seconds.
        /// `0` switches the line off entirely.
        ///
        /// ON by default, unlike `request_timeout_secs`, because it changes nothing a client can
        /// observe — it is a log line, not a policy — and a server with no throughput signal is the
        /// state this knob exists to end. It is ACTIVITY-ONLY: an interval in which nothing
        /// happened emits nothing, so an idle server's log stays clean and the knob is only worth
        /// reaching for when the log itself is expensive.
        stats_interval_secs: u64 = 5,
        /// `INFR_SERVE_ALLOWED_HOSTS`: the host names a request's `Host` may carry, comma-separated
        /// in the environment, a list in a file. `*` turns the check off; an empty list is unset.
        /// An entry that is not a bare host name or address (a URL, a path, a `*.x` pattern) stops
        /// the server at startup.
        ///
        /// Unset, the check guards only a KEYLESS LOOPBACK server, and allows the loopback names
        /// (`localhost`, `127.0.0.1`, `[::1]`) and the bind host, on any port, and a
        /// request with no `Host`. That is DNS-rebinding protection: a web page whose hostname
        /// re-resolves to `127.0.0.1` is same-origin with the server and could otherwise drive
        /// it, but its requests carry its own hostname. A server with an API key has chosen its
        /// exposure and is not checked. A server bound to a non-loopback address refuses to start
        /// without a key or this list. Set, the listed
        /// names are allowed IN ADDITION to the loopback ones, and the check applies whatever the
        /// bind address or key — the reverse-proxy and custom-hostname case. `/health` is never
        /// checked.
        allowed_hosts: Option<Vec<String>> = None,
        /// `INFR_SERVE_SSE_KEEPALIVE_SECS`: how long a streamed reply may go quiet before the
        /// server sends an SSE comment line, or on `/v1/messages` a `ping` event, in seconds. `0`
        /// sends none; an interval past the server's ceiling (`MAX_SSE_KEEPALIVE` in infr-server)
        /// is held to that ceiling.
        ///
        /// A long prefill or a grammar-forced tool call sends nothing until the first token, and a
        /// proxy with an idle timeout cuts a stream that has been silent too long. A comment line
        /// is ignored by every conforming SSE parser, so it keeps the connection alive without
        /// changing what the client reads. The default is axum's own keep-alive interval.
        sse_keepalive_secs: u64 = 15,
        /// `INFR_SERVE_MAX_BODY_BYTES`: the largest request body accepted, in bytes; a larger one
        /// is a `413`. `0` is refused in the environment; from the file or `--set` the server
        /// takes its default instead, which is axum's own default body limit.
        max_body_bytes: u64 = 2_097_152,
        /// Declared multi-model table (`[serve.models.<id>]`), keyed by wire model id. Config file
        /// and `--set` only (no `INFR_*` env twin).
        models: ServeModelMap = ServeModelMap::default(),
        /// Maximum simultaneously resident models per device (`None` = the byte budget decides).
        max_resident: Option<usize> = None,
        /// Minimum residency duration in seconds before a loaded model may be parked (`0` = no
        /// minimum residency hold).
        min_resident_secs: u64 = 0,
        /// Batching hold in seconds before switching to another waiting model (`0` = no hold).
        switch_hold_secs: u64 = 0,
        /// Optional tighter deadline in seconds for waiting on a model load or generation slot
        /// (`0` = falls back to `serve.request_timeout_secs`).
        queue_timeout_secs: u64 = 0,
    }
}
