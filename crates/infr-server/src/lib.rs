//! OpenAI-compatible HTTP server (axum + SSE). Talks to `infr-chat` and `infr-core`'s config and
//! shutdown — never the GPU.
//!
//! The wire mapping follows the OpenAI chat-completions shape: replies stream as
//! `chat.completion.chunk` deltas, reasoning text goes in `reasoning_content`, apart from
//! `content`, and tool calls go in `tool_calls`. See docs/architecture.md.
//!
//! Routes (`auth` = gated by `serve.api_keys` when any is configured — see `auth_gate`):
//!   GET  /health                -> 200 OK, or 503 once a backend is poisoned           (open)
//!   GET  /v1/models             -> { object: "list", data: [{ id, object, owned_by }] } (auth)
//!   GET  /metrics               -> Prometheus text exposition (see `metrics`)          (auth)
//!   GET  /status                -> JSON: per-model backend, device, ctx, slots, memory (auth)
//!   POST /v1/chat/completions   -> chat.completion | SSE chat.completion.chunk stream   (auth)
//!   POST /v1/completions        -> text_completion | SSE text_completion stream (raw prompt, no template) (auth)
//!
//! Process-level limits bound a request: `serve.max_reply_tokens` (tokens per reply — see
//! `clamp_max_tokens`) and `serve.request_timeout_secs` (per-request wall-clock deadline, covering
//! both queue wait and generation — see `request_timeout`). Both are `serve.*` config, never read
//! from the environment here.
//!
//! Every route but `/health` also passes the `Host` check (`host::host_gate`,
//! `serve.allowed_hosts`), which guards a keyless loopback server against DNS rebinding.
//!
//! Delta mapping:
//!   `Delta::Reasoning`  -> `delta.reasoning_content`
//!   `Delta::Content`    -> `delta.content`
//!   `Delta::ToolCall`   -> `delta.tool_calls[]`  (finish_reason "tool_calls")

use std::{
    convert::Infallible,
    net::SocketAddr,
    sync::{
        Arc,
        atomic::{AtomicBool, AtomicI64, AtomicU8, AtomicU64, Ordering},
    },
    time::{Duration, Instant, SystemTime, UNIX_EPOCH},
};

use axum::{
    Json, Router,
    extract::{DefaultBodyLimit, State, rejection::JsonRejection},
    http::{HeaderMap, StatusCode},
    middleware,
    response::{
        IntoResponse, Response,
        sse::{Event, KeepAlive, Sse},
    },
    routing::{get, post},
};
use infr_chat::{ChatMessage, Delta, ToolCall};
use infr_core::config::{Config, TEMPERATURE_RANGE, TOP_P_RANGE};
use serde::{Deserialize, Serialize};

mod auth;
mod chat;
mod completions;
mod error;
mod generator;
mod host;
mod idle;
mod limits;
mod logprobs;
mod metrics;
mod oai;
mod request;
mod runner;
mod state;
mod stats;
mod status;
mod stop;
#[cfg(all(test, unix))]
mod uds_tests;

pub use infr_chat::ToolChoice;
pub use logprobs::{ChatLogprobs, ChatTokenLogprob, ChatTokenLogprobAlt, LogprobStops, TokenText};
pub use oai::{
    AssistantMessage, ChatCompletionChunk, ChatCompletionResponse, ChatMessageDto, ChunkChoice,
    CompletionChoice, DeltaPayload, ModelCard, ModelsResponse, OAIFunction, OAIToolCall,
    PromptTokensDetails, UsageInfo, flatten_content,
};
pub use request::{
    ChatRequest, GenParams, LogitBiasArg, ParamError, ResponseFormat, StreamOptions,
};
pub use status::{DeviceMemory, GeneratorStatus};
pub use stop::StopMatcher;

#[cfg(test)]
use auth::matching_key;
use auth::{
    auth_gate, check_prefix_cache_partition, configured_api_keys, request_tenant, require_auth,
};
use chat::chat_completions_handler;
use error::{
    body_rejection, error_body, error_response, invalid_request, json_error, param_error,
    request_error_body, sse_error_event,
};
use generator::generate;
pub use generator::{ChatGenerator, ChatOutcome, ContextLengthExceeded, Finish, PreparedRequest};
#[cfg(test)]
use limits::{DEFAULT_MAX_REPLY_TOKENS, MAX_SSE_KEEPALIVE};
use limits::{clamp_max_tokens, max_body_bytes, max_reply_tokens, request_timeout, sse_keep_alive};
use oai::{CHAT_INPUT, dto_to_engine, make_id, tool_call_id, unix_ts};
use request::{
    MAX_TOP_LOGPROBS, check_against_model, minus_one_is_unset, parse_tool_choice,
    validate_tool_choice, validate_tools, whole_number, whole_or_absent,
};
use runner::{ReqCtx, RequestDeadline, prepare_bounded, run_streamed, run_unary};
pub use state::AppState;
use state::ModelEntry;
use stats::{
    ActiveGuard, QueuedGuard, ReqRecord, ReqTally, RequestStart, ServeStats, log_request_done,
    log_request_start, next_req_id, stats_interval, stats_reporter,
};

// ---------------------------------------------------------------------------
// Router
// ---------------------------------------------------------------------------

/// Build the axum [`Router`].  Extracted so tests can call it with a [`AppState::headless`] state.
///
/// The `Host` check is layered over every route but `/health`, which is added after it: a layer
/// wraps only the routes already on the router.
pub fn build_router(state: AppState) -> Router {
    let body_limit = max_body_bytes(&state.cfg);
    Router::new()
        .route("/v1/models", get(models_handler))
        .route("/metrics", get(metrics::metrics_handler))
        .route("/status", get(status::status_handler))
        .route(
            "/v1/chat/completions",
            post(chat_completions_handler)
                .route_layer(middleware::from_fn_with_state(state.clone(), require_auth)),
        )
        .route(
            "/v1/completions",
            post(completions::completions_handler)
                .route_layer(middleware::from_fn_with_state(state.clone(), require_auth)),
        )
        .layer(middleware::from_fn_with_state(
            state.clone(),
            host::host_gate,
        ))
        .route("/health", get(health_handler))
        .layer(DefaultBodyLimit::max(body_limit))
        .with_state(state)
}

// ---------------------------------------------------------------------------
// Server entry point
// ---------------------------------------------------------------------------

/// Start the OpenAI-compatible server bound to `addr`, serving `generator` under `model_id` with
/// `n_parallel` concurrent generation slots (`--parallel N`).
///
/// # Errors
///
/// A `serve.*` setting that cannot be honoured, an address that cannot be bound, or a failure
/// of the accept loop.
pub async fn serve(
    generator: Arc<dyn ChatGenerator>,
    model_id: String,
    addr: SocketAddr,
    n_parallel: usize,
    cfg: Arc<Config>,
) -> anyhow::Result<()> {
    serve_state(AppState::new(generator, model_id, n_parallel, cfg), addr).await
}

/// Start the OpenAI-compatible server on an already-bound `listener`, serving `generator` under
/// `model_id` with `n_parallel` concurrent generation slots (`--parallel N`).
///
/// Use this when the caller needs to bind an ephemeral port (`127.0.0.1:0`) and inspect
/// [`tokio::net::TcpListener::local_addr`] without dropping and rebinding the socket.
///
/// # Errors
///
/// A `serve.*` setting that cannot be honoured, an unqueryable listener address, or a failure
/// of the accept loop.
pub async fn serve_listener(
    generator: Arc<dyn ChatGenerator>,
    model_id: String,
    listener: tokio::net::TcpListener,
    n_parallel: usize,
    cfg: Arc<Config>,
) -> anyhow::Result<()> {
    serve_state_listener(
        AppState::new(generator, model_id, n_parallel, cfg),
        listener,
    )
    .await
}

/// Start the server hosting SEVERAL models at once, each routed by its `model_id` and admitted with
/// its own `n_parallel` slot count (`entries[0]` is the default route). This is the multi-device
/// host (`infr multi`): each generator can be pinned to a different physical GPU, and the server
/// dispatches a request to the generator for the model it names. Graceful shutdown drains EVERY
/// model's in-flight requests before any backend drops (the axum layer stops accepting, then each
/// generation returns at its next abort poll — see `shutdown_latched`); when `serve_multi`
/// returns, the runtime drops and every backend's device is destroyed in turn.
///
/// # Errors
///
/// As [`serve`].
///
/// # Panics
///
/// If `entries` is empty (see [`AppState::multi`]).
pub async fn serve_multi(
    entries: Vec<(String, Arc<dyn ChatGenerator>, usize)>,
    addr: SocketAddr,
    cfg: Arc<Config>,
) -> anyhow::Result<()> {
    serve_state(AppState::multi(entries, cfg), addr).await
}

/// Validate startup config before binding or accepting.
fn check_serve_config(cfg: &Config) -> anyhow::Result<()> {
    host::check_allowed_hosts(cfg)?;
    check_prefix_cache_partition(cfg)?;
    Ok(())
}

/// Start the server on a listener the caller already imported. `serve` and [`serve_multi`] do
/// not read the process environment and do not look for an inherited socket: the CLI calls
/// [`infr_plat::socket::activated_listener`] and passes the result here, so an embedder that
/// bound `addr` itself is unaffected.
///
/// # Errors
///
/// As [`serve`], or when `listener` is not a non-blocking stream socket this build can serve.
pub async fn serve_activated(
    generator: Arc<dyn ChatGenerator>,
    model_id: String,
    listener: infr_plat::socket::ActivatedListener,
    n_parallel: usize,
    cfg: Arc<Config>,
) -> anyhow::Result<()> {
    serve_activated_state(
        AppState::new(generator, model_id, n_parallel, cfg),
        listener,
    )
    .await
}

/// [`serve_multi`] on a listener the caller already imported. See [`serve_activated`].
///
/// # Errors
///
/// As [`serve_multi`], or when `listener` is not a non-blocking stream socket this build can serve.
///
/// # Panics
///
/// If `entries` is empty (see [`AppState::multi`]).
pub async fn serve_multi_activated(
    entries: Vec<(String, Arc<dyn ChatGenerator>, usize)>,
    listener: infr_plat::socket::ActivatedListener,
    cfg: Arc<Config>,
) -> anyhow::Result<()> {
    serve_activated_state(AppState::multi(entries, cfg), listener).await
}

/// Bind `addr` and run the axum server over a fully-built [`AppState`] (single- or multi-model).
async fn serve_state(state: AppState, addr: SocketAddr) -> anyhow::Result<()> {
    check_serve_config(&state.cfg)?;
    let listener = tokio::net::TcpListener::bind(addr).await?;
    let bound = listener.local_addr()?;
    serve_incoming(state, listener, host::Bind::Tcp(bound)).await
}

/// Run the axum server over a fully-built [`AppState`] on an already-bound `listener`.
pub(crate) async fn serve_state_listener(
    state: AppState,
    listener: tokio::net::TcpListener,
) -> anyhow::Result<()> {
    let bound = listener.local_addr()?;
    serve_incoming(state, listener, host::Bind::Tcp(bound)).await
}

#[cfg(unix)]
async fn serve_unix(state: AppState, listener: tokio::net::UnixListener) -> anyhow::Result<()> {
    let addr = listener.local_addr()?;
    if addr.as_pathname().is_none() {
        anyhow::bail!(
            "abstract or unnamed unix sockets are refused; they have no filesystem permissions"
        );
    }
    serve_incoming(state, listener, host::Bind::Unix).await
}

pub(crate) async fn serve_activated_state(
    state: AppState,
    listener: infr_plat::socket::ActivatedListener,
) -> anyhow::Result<()> {
    use infr_plat::socket::ActivatedListener;
    match listener {
        ActivatedListener::Tcp(listener) => {
            let listener = tokio::net::TcpListener::from_std(listener)?;
            serve_state_listener(state, listener).await
        }
        #[cfg(unix)]
        ActivatedListener::Unix(listener) => {
            let listener = tokio::net::UnixListener::from_std(listener)?;
            serve_unix(state, listener).await
        }
        _ => anyhow::bail!("this build cannot serve the inherited listener"),
    }
}

/// The one place the listener, the graceful-shutdown latch, and `axum::serve` live. `bind` is
/// what the `Host` check sees; `listener`'s own address is only for the listening log.
async fn serve_incoming<L>(mut state: AppState, listener: L, bind: host::Bind) -> anyhow::Result<()>
where
    L: axum::serve::Listener,
    L::Addr: std::fmt::Debug,
{
    check_serve_config(&state.cfg)?;
    let n_models = state.models.len();
    let addr = listener.local_addr()?;
    state.bind = Some(bind);
    // The periodic throughput reporter, unless `serve.stats_interval_secs` is 0. It reads the
    // SAME shutdown latch the drain path does, and it is aborted here as well: whichever way the
    // server ends, no task is left ticking.
    let reporter = stats_interval(&state.cfg)
        .map(|period| tokio::spawn(stats_reporter(state.clone(), period)));
    let idle_secs = state.cfg.serve.idle_exit_secs;
    let activity = Arc::new(idle::Activity::default());
    let mut router = build_router(state);
    if idle_secs > 0 {
        // The model is loaded. The idle clock starts at listen, not at process start.
        activity.start_serving();
        // Extension is the outer layer (added last) so `track` can read it.
        router = router
            .layer(middleware::from_fn(idle::track))
            .layer(axum::Extension(activity.clone()));
    }
    tracing::info!(?addr, %n_models, idle_secs, "infr-server listening");
    let served = axum::serve(listener, router)
        .with_graceful_shutdown(server_shutdown(activity, idle_secs))
        .await;
    if let Some(h) = reporter {
        h.abort();
    }
    served?;
    Ok(())
}

/// Stop accepting on SIGINT/SIGTERM, or — when `idle_secs` is non-zero — once the server has
/// had no request and no in-flight generation for that long.
///
/// Idle exit does not set the process shutdown latch. That latch aborts a decode as a signal
/// would; an idle exit instead lets the current requests finish and returns, so a socket
/// supervisor can start the process again on the next connection.
async fn server_shutdown(activity: Arc<idle::Activity>, idle_secs: u64) {
    if idle_secs == 0 {
        shutdown_latched().await;
        return;
    }
    tokio::select! {
        _ = shutdown_latched() => {}
        _ = activity.wait_idle(Duration::from_secs(idle_secs)) => {
            tracing::info!(idle_secs, "idle timeout reached — shutting down");
        }
    }
}

/// Resolves once the process-wide shutdown latch is set (SIGINT/SIGTERM — see
/// [`infr_core::shutdown`]), which is `axum`'s cue to stop accepting connections and let the
/// in-flight ones finish. The requests themselves see the SAME latch through the decode loop's
/// abort poll, so each one stops issuing new GPU work at its next token/chunk boundary, drains what
/// it already submitted, and returns what it had — then `serve` returns, the runtime drops, the
/// engine drops, and the Vulkan device is destroyed properly. No `process::exit` anywhere on this
/// path: exiting under a live submit is the bug this whole mechanism exists to prevent.
///
/// A POLL rather than `tokio::signal::ctrl_c`, on purpose: the CLI already owns SIGINT and
/// SIGTERM via `sigaction`, and `tokio::signal` would install its OWN handler over the top of it —
/// last writer wins, and the loser's semantics (in this case, "drain the GPU") silently vanish. One
/// handler, one latch, everything downstream reads the latch.
async fn shutdown_latched() {
    while !infr_core::shutdown::shutdown_requested() {
        tokio::time::sleep(std::time::Duration::from_millis(50)).await;
    }
    tracing::info!("shutdown requested — draining in-flight requests");
}

// ---------------------------------------------------------------------------
// Handlers
// ---------------------------------------------------------------------------

/// Deliberately UNAUTHENTICATED, even when `serve.api_keys` is configured. A load balancer, a
/// container orchestrator or an uptime probe has to reach this without holding the operator's
/// bearer token, and the response is a bare 200 with no body: it discloses nothing about the model
/// set, the config, or the machine. Every route that DOES disclose something is gated — see
/// [`auth_gate`].
///
/// 503 once any hosted model's backend is poisoned ([`ChatGenerator::poisoned`]): that backend
/// answers every request with an error until the process restarts, so a supervisor or load
/// balancer should stop sending traffic and restart it. Any one poisoned model fails the whole
/// probe, because `/health` is per process and the remedy, a restart, is too; the status code
/// alone says so, the body stays empty.
async fn health_handler(State(state): State<AppState>) -> StatusCode {
    if state.any_poisoned() {
        StatusCode::SERVICE_UNAVAILABLE
    } else {
        StatusCode::OK
    }
}

/// The hosted model list — GATED by the same bearer check as `/v1/chat/completions`.
///
/// This endpoint enumerates every model id the process is serving. With `serve.api_keys` set the
/// operator has said the server is not open to whoever can reach the port, and an unauthenticated
/// caller must not be able to inventory what is hosted (which names to try, how many devices are
/// behind it, which private fine-tune is loaded) — that is reconnaissance.
///
/// Returns a [`Response`] rather than `Json<ModelsResponse>` so the 401 can share the body shape
/// the chat handler returns. With auth DISABLED (the default) [`auth_gate`] returns `None` and the
/// endpoint is open.
async fn models_handler(State(state): State<AppState>, headers: HeaderMap) -> Response {
    if let Some(denied) = auth_gate(&state.cfg, &headers) {
        return denied;
    }
    Json(ModelsResponse {
        object: "list",
        data: state
            .models
            .iter()
            .map(|m| ModelCard {
                id: m.id.to_string(),
                object: "model",
                owned_by: "local",
            })
            .collect(),
    })
    .into_response()
}

// ---------------------------------------------------------------------------
// Tests
// ---------------------------------------------------------------------------

#[cfg(test)]
#[path = "lib_tests.rs"]
mod tests;
