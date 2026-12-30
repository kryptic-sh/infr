//! The bounds `serve.*` puts on a request: reply tokens, body size, deadline and keep-alive.

use std::time::Duration;

use infr_core::config::Config;

/// Default ceiling for `max_tokens`/`max_completion_tokens` when `INFR_SERVE_MAX_REPLY_TOKENS` is
/// unset — generous but finite, so one request cannot pin a slot for an absurd budget.
pub const DEFAULT_MAX_REPLY_TOKENS: u32 = 131_072;

/// The configured `max_tokens` ceiling: `serve.max_reply_tokens` (`INFR_SERVE_MAX_REPLY_TOKENS`) if
/// a positive integer, else [`DEFAULT_MAX_REPLY_TOKENS`]. Read per-request off the borrowed
/// `Config` the [`AppState`](crate::AppState) owns.
///
/// The `> 0` guard stays HERE, at the accessor: the env layer already drops a non-positive
/// `INFR_SERVE_MAX_REPLY_TOKENS`, but a config FILE can name the same field, and "must be a
/// positive integer, else the default" is this knob's grammar whatever layer supplied it.
pub fn max_reply_tokens(cfg: &Config) -> u32 {
    let cap = cfg.serve.max_reply_tokens;
    if cap > 0 {
        cap
    } else {
        DEFAULT_MAX_REPLY_TOKENS
    }
}

/// Clamp an explicit `max_tokens` to `cap`. `None` (unset) passes through untouched — the generator
/// keeps applying its own `INFR_MAX_NEW` default, so behaviour is unchanged for requests that don't
/// ask for a budget. Only an absurdly large EXPLICIT value is capped.
pub fn clamp_max_tokens(requested: Option<u32>, cap: u32) -> Option<u32> {
    requested.map(|v| v.min(cap))
}

/// The configured request body limit: `serve.max_body_bytes` if positive, else the default (the
/// env layer drops a zero, and this guard gives a config FILE's zero the same meaning).
pub fn max_body_bytes(cfg: &Config) -> usize {
    let n = match cfg.serve.max_body_bytes {
        0 => Config::default().serve.max_body_bytes,
        n => n,
    };
    usize::try_from(n).unwrap_or(usize::MAX)
}

/// The configured SSE keep-alive interval, or `None` when `serve.sse_keepalive_secs` is `0`.
pub fn sse_keep_alive(cfg: &Config) -> Option<Duration> {
    let secs = cfg.serve.sse_keepalive_secs;
    (secs > 0).then(|| Duration::from_secs(secs).min(MAX_SSE_KEEPALIVE))
}

/// The longest keep-alive interval honoured. axum arms the timer as `Instant::now() + interval`,
/// which panics on overflow for an interval near `u64::MAX` seconds; a quiet stream is never
/// worth keeping open longer than this anyway.
pub const MAX_SSE_KEEPALIVE: Duration = Duration::from_secs(24 * 60 * 60);

/// The configured per-request wall-clock deadline, or `None` for "unbounded" — which is the
/// DEFAULT (`serve.request_timeout_secs` = 0).
///
/// `0` and unset are the same thing on purpose: the knob's whole grammar is "seconds, or 0 for no
/// deadline", so an operator can disarm a deadline a config file set by exporting
/// `INFR_REQUEST_TIMEOUT_SECS=0` — a `None`-only spelling could not express that from the
/// environment (see the env layer's note on why this knob is NOT `.filter(|v| v > 0)`).
///
/// Why a deadline exists at all: nothing else bounds how long one request may occupy a `--parallel`
/// slot. `max_reply_tokens` bounds TOKENS, and its default is many hours on a slow model. Why
/// it is OFF by default: firing mid-generation truncates a legitimate long reply, and only the
/// operator knows their model's token rate.
pub fn request_timeout(cfg: &Config) -> Option<Duration> {
    let secs = cfg.serve.request_timeout_secs;
    (secs > 0).then(|| Duration::from_secs(secs))
}

/// Optional tighter deadline for waiting on model load or a generation slot
/// (`serve.queue_timeout_secs`). `0` (the default) returns `None`, falling back to
/// [`request_timeout`].
pub fn queue_timeout(cfg: &Config) -> Option<Duration> {
    let secs = cfg.serve.queue_timeout_secs;
    (secs > 0).then(|| Duration::from_secs(secs))
}
