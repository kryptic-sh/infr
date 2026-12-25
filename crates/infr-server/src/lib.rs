//! OpenAI- and Anthropic-compatible HTTP server (axum + SSE). Talks to `infr-chat` and
//! `infr-core`'s config and shutdown — never the GPU.
//!
//! The wire mapping follows the OpenAI chat-completions shape: replies stream as
//! `chat.completion.chunk` deltas, reasoning text goes in `reasoning_content`, apart from
//! `content`, and tool calls go in `tool_calls`. See docs/architecture.md.
//!
//! Routes (`auth` = gated by `serve.api_keys` when any is configured — see `auth_gate`):
//!   GET  /health                -> 200 OK, or 503 once a backend is poisoned           (open)
//!   GET  /v1/models             -> { object: "list", data: [model card] }               (auth)
//!   GET  /v1/models/{id}        -> one model card (the id may hold slashes)             (auth)
//!   GET  /metrics               -> Prometheus text exposition (see `metrics`)          (auth)
//!   GET  /status                -> JSON: per-model backend, device, ctx, slots, memory (auth)
//!   POST /v1/chat/completions   -> chat.completion | SSE chat.completion.chunk stream   (auth)
//!   POST /v1/chat/completions/input_tokens -> { object, input_tokens }, without generating (auth)
//!   POST /v1/completions        -> text_completion | SSE text_completion stream (raw prompt, no template) (auth)
//!   POST /v1/messages           -> Anthropic `message` | SSE message events (see `anthropic`)  (auth)
//!   POST /v1/messages/count_tokens -> { input_tokens }, without generating             (auth)
//!   POST /v1/responses          -> OpenAI `response` (non-streamed; see `responses`)       (auth)
//!   POST /v1/responses/input_tokens -> { object, input_tokens }, without generating        (auth)
//!   POST /v1/embeddings         -> OpenAI `list` of embedding vectors                    (auth)
//!
//! Process-level limits bound a request: `serve.max_reply_tokens` (tokens per reply — see
//! `clamp_max_tokens`) and `serve.request_timeout_secs` (per-request wall-clock deadline, covering
//! both queue wait and generation — see `request_timeout`). Both are `serve.*` config, never read
//! from the environment here.
//!
//! Every route but `/health` also passes the `Host` check (`host::host_gate`,
//! `serve.allowed_hosts`), which guards a keyless loopback server against DNS rebinding. A
//! non-loopback address is served only with an API key or that list ([`check_serve_config`]).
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
use infr_core::RequestCancelled;
use infr_core::config::{
    Config, MAX_REPEAT_LAST_N, MIN_P_RANGE, PENALTY_RANGE, TEMPERATURE_RANGE, TOP_P_RANGE,
    valid_repeat_penalty,
};
use serde::{Deserialize, Serialize};

mod admit;
mod anthropic;
mod auth;
mod chat;
mod completions;
mod drain;
mod embeddings;
mod error;
mod failure;
mod generator;
mod host;
mod idle;
mod limits;
mod logprobs;
mod manager;
mod metrics;
mod models;
mod oai;
mod refusal;
mod request;
mod responses;
mod runner;
mod state;
mod stats;
mod status;
mod stop;
mod turn;
#[cfg(all(test, unix))]
mod uds_tests;
mod unsupported;

pub use infr_chat::ToolChoice;
pub use logprobs::{ChatLogprobs, ChatTokenLogprob, ChatTokenLogprobAlt, LogprobStops, TokenText};
pub use manager::{
    DeviceStatusSnapshot, LoadedModel, ManagedModel, ManagerPolicy, ModelLoader, ModelManager,
    ModelPolicy, ModelResidencySnapshot, ModelState, ModelStateSnapshot, ParkReason,
    PlacementFingerprint, ReplicaGroup, ResidentEngine, WaitModelError, idle_sweeper,
};
pub use oai::{
    AssistantMessage, ChatCompletionChunk, ChatCompletionResponse, ChatMessageDto, ChunkChoice,
    CompletionChoice, CompletionTokensDetails, DeltaPayload, ModelCard, ModelsResponse,
    OAIFunction, OAIToolCall, PromptTokensDetails, UsageInfo, flatten_content,
};
pub use request::{
    ChatRequest, GenParams, LogitBiasArg, ParamError, ResponseFormat, StreamOptions, ThinkingAsk,
};
pub use status::{DeviceMemory, GeneratorStatus};
pub use stop::StopMatcher;

use admit::{Admitted, Asked, Counted, Endpoint, Prompt, admit};

#[cfg(test)]
use auth::matching_key;
use auth::{
    auth_gate, check_prefix_cache_partition, configured_api_keys, request_session, request_tenant,
    require_auth,
};
use chat::{chat_completions_handler, chat_input_tokens_handler};
use error::{openai_event, openai_response, openai_status};
use failure::{Failure, FailureKind, Logged};
pub use generator::{
    ChatGenerator, ChatOutcome, ContextLengthExceeded, EmbeddingInput, EmbeddingOutcome,
    EmbeddingVector, Finish, FirstToken, PreparedRequest, RequestedReply,
};
use generator::{complete, generate};
#[cfg(test)]
use limits::{DEFAULT_MAX_REPLY_TOKENS, MAX_SSE_KEEPALIVE};
use limits::{
    clamp_max_tokens, max_body_bytes, max_reply_tokens, queue_timeout, request_timeout,
    sse_keep_alive,
};
use oai::{CHAT_INPUT, dto_to_engine, make_id, tool_call_id, unix_ts};
use refusal::{log_unprepared, refuse, refuse_body};
use request::{
    MAX_TOP_LOGPROBS, check_against_model, minus_one_is_unset, null_is_default, parse_tool_choice,
    validate_tool_choice, validate_tools, whole_number,
};
use runner::{
    ReqCtx, RequestCount, RequestDeadline, StreamJob, Wire, prepare_bounded, run_streamed,
    run_streamed_early, run_streamed_early_channel, run_unary,
};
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
///
/// The router does not check its settings or the address it is served on: a caller that serves it
/// runs [`check_serve_config`] first. Its `Host` check applies to a router that does not know its
/// bind address only when `serve.allowed_hosts` is set.
pub fn build_router(state: AppState) -> Router {
    let body_limit = max_body_bytes(&state.cfg);
    Router::new()
        .route("/v1/models", get(models::list_handler))
        .route("/v1/models/{*id}", get(models::model_handler))
        .route("/metrics", get(metrics::metrics_handler))
        .route("/status", get(status::status_handler))
        .route(
            "/v1/chat/completions",
            post(chat_completions_handler)
                .route_layer(middleware::from_fn_with_state(state.clone(), require_auth)),
        )
        .route(
            "/v1/chat/completions/input_tokens",
            post(chat_input_tokens_handler)
                .route_layer(middleware::from_fn_with_state(state.clone(), require_auth)),
        )
        .route(
            responses::RESPONSES_PATH,
            post(responses::responses_handler)
                .route_layer(middleware::from_fn_with_state(state.clone(), require_auth)),
        )
        .route(
            responses::INPUT_TOKENS_PATH,
            post(responses::input_tokens_handler)
                .route_layer(middleware::from_fn_with_state(state.clone(), require_auth)),
        )
        .route(
            anthropic::MESSAGES_PATH,
            post(anthropic::messages_handler)
                .route_layer(middleware::from_fn_with_state(state.clone(), require_auth)),
        )
        .route(
            "/v1/messages/count_tokens",
            post(anthropic::count_tokens_handler)
                .route_layer(middleware::from_fn_with_state(state.clone(), require_auth)),
        )
        .route(
            "/v1/completions",
            post(completions::completions_handler)
                .route_layer(middleware::from_fn_with_state(state.clone(), require_auth)),
        )
        .route(
            embeddings::EMBEDDINGS_PATH,
            post(embeddings::embeddings_handler)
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
/// What [`check_serve_config`] refuses, an address that cannot be bound, or a failure of the
/// accept loop.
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
/// What [`check_serve_config`] refuses, an unqueryable listener address, or a failure of the
/// accept loop.
pub async fn serve_listener(
    generator: Arc<dyn ChatGenerator>,
    model_id: String,
    listener: tokio::net::TcpListener,
    n_parallel: usize,
    cfg: Arc<Config>,
) -> anyhow::Result<()> {
    serve_listener_with_shutdown(
        generator,
        model_id,
        listener,
        n_parallel,
        cfg,
        std::future::pending(),
    )
    .await
}

/// Start the OpenAI-compatible server on an already-bound `listener` and end it when `stop`
/// resolves or the process's shutdown latch is set (SIGINT/SIGTERM), whichever comes first.
///
/// This is [`serve_listener`] for a caller that runs another process beside the server and must
/// stop serving — draining in-flight requests first — the moment that process exits, without
/// latching the process-wide shutdown signal.
///
/// # Errors
///
/// What [`check_serve_config`] refuses, an unqueryable listener address, or a failure of the
/// accept loop.
pub async fn serve_listener_with_shutdown(
    generator: Arc<dyn ChatGenerator>,
    model_id: String,
    listener: tokio::net::TcpListener,
    n_parallel: usize,
    cfg: Arc<Config>,
    stop: impl std::future::Future<Output = ()> + Send + 'static,
) -> anyhow::Result<()> {
    serve_state_listener(
        AppState::new(generator, model_id, n_parallel, cfg),
        listener,
        stop,
    )
    .await
}

/// Start the server hosting SEVERAL models (or multiple replicas of the same model) at once, each
/// routed by its `model_id` and admitted with its own `n_parallel` slot count (the first distinct
/// `model_id` is the default route). Entries sharing a `model_id` are load-balanced across their
/// replicas (least-loaded first, round-robin on ties). This is the multi-device host
/// (`infr multi`): each generator can be pinned to a different physical GPU, and the server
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

/// Start the server over a pre-built [`ModelManager`] (supporting pinned resident models,
/// lazy on-demand declared models, and idle parking).
///
/// # Errors
///
/// As [`serve`].
pub async fn serve_manager(
    manager: ModelManager,
    addr: SocketAddr,
    cfg: Arc<Config>,
) -> anyhow::Result<()> {
    serve_state(AppState::from_manager(manager, cfg), addr).await
}

/// Validate the `serve.*` settings for a server on `addr`. [`serve`], [`serve_listener`],
/// [`serve_multi`] and [`serve_manager`] run this before they accept; a caller with a model to
/// load can run it first, and one that serves [`build_router`] itself must.
///
/// # Errors
/// A setting that cannot be honoured, or a non-loopback `addr` with neither an API key nor
/// `serve.allowed_hosts`.
pub fn check_serve_config(cfg: &Config, addr: SocketAddr) -> anyhow::Result<()> {
    host::check_allowed_hosts(cfg)?;
    host::check_exposure(cfg, addr)?;
    check_prefix_cache_partition(cfg)?;
    if cfg.serve.max_resident == Some(0) {
        anyhow::bail!("serve.max_resident must be at least 1 (got 0)");
    }
    cfg.serve.models.validate().map_err(anyhow::Error::msg)?;
    if !cfg.serve.models.is_empty()
        && (cfg.multi.pipeline.is_some()
            || cfg.multi.tensor_parallel.is_some()
            || cfg.multi.expert_parallel.is_some())
    {
        let ids: Vec<&str> = cfg.serve.models.keys().collect();
        anyhow::bail!(
            "declared model(s) {} under `[serve.models.*]` cannot be combined with `[multi]` \
             pipeline/tensor-parallel/expert-parallel splits; serve a multi-GPU split on its own \
             with single-model `infr serve <MODEL>`",
            ids.join(", ")
        );
    }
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

/// [`serve_manager`] on a listener the caller already imported. See [`serve_activated`].
///
/// # Errors
///
/// As [`serve_manager`], or when `listener` is not a non-blocking stream socket this build can
/// serve.
pub async fn serve_manager_activated(
    manager: ModelManager,
    listener: infr_plat::socket::ActivatedListener,
    cfg: Arc<Config>,
) -> anyhow::Result<()> {
    serve_activated_state(AppState::from_manager(manager, cfg), listener).await
}

/// The address [`check_serve_config`]'s exposure rule reads for a listener the caller imported: a
/// TCP listener's bound address, or a loopback address for a filesystem Unix socket, which has no
/// TCP address and which only local processes can reach.
///
/// # Errors
///
/// A listener whose own address cannot be read, or one this build cannot serve.
pub fn activated_addr(
    listener: &infr_plat::socket::ActivatedListener,
) -> anyhow::Result<SocketAddr> {
    use infr_plat::socket::ActivatedListener;
    match listener {
        ActivatedListener::Tcp(listener) => Ok(listener.local_addr()?),
        #[cfg(unix)]
        ActivatedListener::Unix(_) => Ok(host::LOCAL_ONLY),
        _ => anyhow::bail!("this build cannot serve the inherited listener"),
    }
}

/// Bind `addr` and run the axum server over a fully-built [`AppState`] (single- or multi-model).
async fn serve_state(state: AppState, addr: SocketAddr) -> anyhow::Result<()> {
    check_serve_config(&state.cfg, addr)?;
    let listener = tokio::net::TcpListener::bind(addr).await?;
    serve_state_listener(state, listener, std::future::pending()).await
}

/// Run the axum server over a fully-built [`AppState`] on an already-bound TCP `listener`. The one
/// place the listener and the graceful-shutdown latches meet; [`drain::serve`] ends the server.
pub(crate) async fn serve_state_listener(
    state: AppState,
    listener: tokio::net::TcpListener,
    stop: impl std::future::Future<Output = ()> + Send + 'static,
) -> anyhow::Result<()> {
    let bound = listener.local_addr()?;
    serve_incoming(state, listener, host::Bind::Tcp(bound), stop).await
}

/// Run the axum server over a fully-built [`AppState`] on an already-bound filesystem Unix
/// `listener`. See [`serve_state_listener`]. A socket with no filesystem path — abstract or
/// unnamed — is refused: nothing on the filesystem can mode-restrict it.
#[cfg(unix)]
async fn serve_unix(state: AppState, listener: tokio::net::UnixListener) -> anyhow::Result<()> {
    let addr = listener.local_addr()?;
    if addr.as_pathname().is_none() {
        anyhow::bail!(
            "abstract or unnamed unix sockets are refused; they have no filesystem permissions"
        );
    }
    serve_incoming(state, listener, host::Bind::Unix, std::future::pending()).await
}

pub(crate) async fn serve_activated_state(
    state: AppState,
    listener: infr_plat::socket::ActivatedListener,
) -> anyhow::Result<()> {
    use infr_plat::socket::ActivatedListener;
    match listener {
        ActivatedListener::Tcp(listener) => {
            let listener = tokio::net::TcpListener::from_std(listener)?;
            serve_state_listener(state, listener, std::future::pending()).await
        }
        #[cfg(unix)]
        ActivatedListener::Unix(listener) => {
            let listener = tokio::net::UnixListener::from_std(listener)?;
            serve_unix(state, listener).await
        }
        _ => anyhow::bail!("this build cannot serve the inherited listener"),
    }
}

/// The one place the listener, the graceful-shutdown latches, and [`drain::serve`] live. `bind`
/// is what the `Host` check sees; `listener`'s own address is only for the listening log.
async fn serve_incoming<L>(
    mut state: AppState,
    listener: L,
    bind: host::Bind,
    stop: impl std::future::Future<Output = ()> + Send + 'static,
) -> anyhow::Result<()>
where
    L: axum::serve::Listener,
    L::Addr: std::fmt::Debug,
{
    let n_models = state.manager.groups().len();
    let n_replicas = state.manager.models().len();
    // The bound address, not the requested one: with port 0 only the listener knows the port a
    // client's `Host` will name. A filesystem Unix socket has no TCP address: only local processes
    // reach it.
    let check_addr = match bind {
        host::Bind::Tcp(addr) => addr,
        #[cfg(unix)]
        host::Bind::Unix => host::LOCAL_ONLY,
    };
    check_serve_config(&state.cfg, check_addr)?;
    let addr = listener.local_addr()?;
    state.bind = Some(bind);
    // The periodic throughput reporter, unless `serve.stats_interval_secs` is 0. It reads the
    // SAME shutdown latch the drain path does, and it is aborted here as well: whichever way the
    // server ends, no task is left ticking.
    let reporter = stats_interval(&state.cfg)
        .map(|period| tokio::spawn(stats_reporter(state.clone(), period)));
    // Background idle-park sweeper when any unpinned model has an idle timeout configured.
    let sweeper = state
        .manager
        .has_idle_park_policy()
        .then(|| tokio::spawn(idle_sweeper(state.manager.clone(), Duration::from_secs(1))));
    let idle_secs = state.cfg.serve.idle_exit_secs;
    let activity = state.activity.clone();
    let models = state.manager.models_arc();
    let mut router = build_router(state);
    if let Some(activity) = &activity {
        // The model is loaded. The idle clock starts at listen, not at process start.
        activity.start_serving();
        // Extension is the outer layer (added last) so `track` can read it.
        router = router
            .layer(middleware::from_fn(idle::track))
            .layer(axum::Extension(activity.clone()));
    }
    tracing::info!(?addr, %n_models, %n_replicas, idle_secs, "infr-server listening");
    let stop = async move {
        tokio::select! {
            () = stop => {}
            () = shutdown_latched() => {}
            () = idle_exit(activity, idle_secs) => {}
        }
    };
    let served = drain::serve(listener, router, models, stop, drain::LIMITS).await;
    if let Some(h) = reporter {
        h.abort();
    }
    if let Some(h) = sweeper {
        h.abort();
    }
    served?;
    Ok(())
}

/// Resolves once the server has had no request and no in-flight generation for `idle_secs` — the
/// idle stop of `serve.idle_exit_secs`. Never resolves when idle exit is off.
///
/// Idle exit does not set the process shutdown latch. That latch aborts a decode as a signal
/// would; an idle exit instead waits for every request to finish and then stops accepting, so a
/// socket supervisor can start the process again on the next connection.
async fn idle_exit(activity: Option<Arc<idle::Activity>>, idle_secs: u64) {
    let Some(activity) = activity.filter(|_| idle_secs > 0) else {
        std::future::pending::<()>().await;
        return;
    };
    activity.wait_idle(Duration::from_secs(idle_secs)).await;
    tracing::info!(idle_secs, "idle timeout reached — shutting down");
}

/// Resolves once the process-wide shutdown latch is set (SIGINT/SIGTERM — see
/// [`infr_core::shutdown`]), which is `axum`'s cue to stop accepting connections and let the
/// in-flight ones finish. The requests themselves see the SAME latch through the decode loop's
/// abort poll, so each one stops issuing new GPU work at its next token/chunk boundary, drains what
/// it already submitted, and returns what it had — then, once the connections have closed or each
/// has reached its limit ([`drain::LIMITS`]), `serve` returns, the runtime drops, the engine
/// drops, and the Vulkan device is destroyed properly. No `process::exit` anywhere on this path:
/// exiting under a live submit is the bug this whole mechanism exists to prevent.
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

// ---------------------------------------------------------------------------
// Tests
// ---------------------------------------------------------------------------

#[cfg(test)]
#[path = "lib_tests.rs"]
mod tests;

#[cfg(test)]
mod golden_tests;
#[cfg(test)]
mod routes_tests;
