//! The `infr serve` process settings.

use super::partial::cfg_struct;

cfg_struct! {
    /// `infr serve` process-level knobs. Per-request sampling is NOT here — it stays on
    /// `RequestCtx`.
    ServeCfg / PartialServeCfg {
        /// `INFR_API_KEYS`: the bearer tokens the HTTP API accepts, one per client (a "tenant"; see
        /// `prefix_cache_per_key`). In the environment and `--set` a comma-separated list, in the
        /// file a list. Unset, empty, or holding only empty entries means NO auth. An empty entry
        /// among others is dropped, not a key that matches an empty token.
        api_keys: Option<Vec<String>> = None,
        /// `INFR_SERVE_PREFIX_CACHE_PER_KEY`: partition the KV prefix cache per API key, so a
        /// request reuses only a prefix cached by a request with the same key. OFF by default, the
        /// cache is shared by every request.
        ///
        /// Shared, a request that reuses a prefix is answered faster and reports it in
        /// `usage.prompt_tokens_details.cached_tokens`, so a client can tell whether another
        /// client's conversation starts with a prefix it guessed. That is no concern for one user
        /// or one trust domain; with mutually distrustful clients, give each a key and turn this
        /// on. The price is cross-client reuse: a system prompt several keys send is prefilled
        /// once per key, and the slots are shared between keys, so one key's cached prefixes
        /// compete with every other's. Requires `api_keys`; the server refuses to start with this
        /// on and no key, since there is nothing to partition by.
        prefix_cache_per_key: bool = false,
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
        /// (`localhost`, `*.localhost`, `127.0.0.1`, `[::1]`) and the bind host, on any port, and a
        /// request with no `Host`. That is DNS-rebinding protection: a web page whose hostname
        /// re-resolves to `127.0.0.1` is same-origin with the server and could otherwise drive
        /// it, but its requests carry its own hostname. A server with an API key, or one bound to
        /// a non-loopback address, has chosen its exposure and is not checked. Set, the listed
        /// names are allowed IN ADDITION to the loopback ones, and the check applies whatever the
        /// bind address or key — the reverse-proxy and custom-hostname case. `/health` is never
        /// checked.
        allowed_hosts: Option<Vec<String>> = None,
        /// `INFR_SERVE_SSE_KEEPALIVE_SECS`: how long a streamed reply may go quiet before the
        /// server sends an SSE comment line, in seconds. `0` sends none; an interval past the
        /// server's ceiling (`MAX_SSE_KEEPALIVE` in infr-server) is held to that ceiling.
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
    }
}
