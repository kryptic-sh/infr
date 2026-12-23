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
        atomic::{AtomicBool, AtomicI64, AtomicU64, Ordering},
        Arc,
    },
    time::{Duration, Instant, SystemTime, UNIX_EPOCH},
};

use axum::{
    extract::{rejection::JsonRejection, DefaultBodyLimit, State},
    http::{HeaderMap, StatusCode},
    middleware,
    response::{
        sse::{Event, KeepAlive, Sse},
        IntoResponse, Response,
    },
    routing::{get, post},
    Json, Router,
};
use infr_chat::{ChatMessage, Delta, ToolCall};
use infr_core::config::{Config, TEMPERATURE_RANGE, TOP_P_RANGE};
use serde::{Deserialize, Serialize};

mod auth;
mod chat;
mod completions;
mod host;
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

pub use logprobs::{ChatLogprobs, ChatTokenLogprob, ChatTokenLogprobAlt, LogprobStops, TokenText};
pub use oai::{
    flatten_content, AssistantMessage, ChatCompletionChunk, ChatCompletionResponse, ChatMessageDto,
    ChunkChoice, CompletionChoice, DeltaPayload, ModelCard, ModelsResponse, OAIFunction,
    OAIToolCall, PromptTokensDetails, UsageInfo,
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
use limits::{clamp_max_tokens, max_body_bytes, max_reply_tokens, request_timeout, sse_keep_alive};
#[cfg(test)]
use limits::{DEFAULT_MAX_REPLY_TOKENS, MAX_SSE_KEEPALIVE};
use oai::{
    body_rejection, dto_to_engine, error_body, error_response, invalid_request, json_error,
    make_id, param_error, request_error_body, sse_error_event, tool_call_id, unix_ts, CHAT_INPUT,
};
use request::{
    minus_one_is_unset, tool_choice_str, validate_tool_choice, validate_tools, whole_number,
    whole_or_absent, MAX_TOP_LOGPROBS,
};
use runner::{prepare_bounded, run_streamed, run_unary, ReqCtx, RequestDeadline};
pub use state::AppState;
use state::ModelEntry;
use stats::{
    log_request_done, log_request_start, next_req_id, stats_interval, stats_reporter, ActiveGuard,
    QueuedGuard, ReqRecord, ReqTally, RequestStart, ServeStats,
};

/// Why generation ended — the OpenAI `finish_reason`. The generator reports it; the handlers
/// serialize it (a tool call still overrides to [`Finish::ToolCalls`] at the wire layer).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Finish {
    /// EOS, or a `stop` sequence fired.
    Stop,
    /// The `max_tokens` / `max_completion_tokens` budget was exhausted.
    Length,
    /// A tool call was emitted.
    ToolCalls,
}

impl Finish {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Stop => "stop",
            Self::Length => "length",
            Self::ToolCalls => "tool_calls",
        }
    }
}

/// Generation backend the server drives — it never knows the model/GPU underneath. Implemented by
/// the CLI's per-arch adapters (`infr-cli`'s `ParallelGenerator` over `infr_llama::ParallelSeam` for
/// the Vulkan seam; `SeamGenerator` wraps any `infr_llama::ChatModel` for the rest, including
/// `DiffusionGemmaChat` — see `docs/models/diffusion-gemma.md`).
///
/// [`GenParams`] carries the request's PER-REQUEST sampling config (temperature/top_p/top_k/seed/
/// penalties/stop/max_tokens). Every field is an `Option` whose `None` means "inherit the process
/// default" — so a request that sends nothing generates EXACTLY as it did before this existed.
///
/// **`&self`, `Send + Sync`.** This is the whole concurrency contract: the server calls `chat` from
/// N request tasks at once and the generator is responsible for its own slot allocation and GPU
/// turn-taking. A `&mut self`
/// behind a lock held for a whole generation would make each request wait for the one before. An
/// implementation that genuinely cannot run concurrently (CPU / Metal / diffusion today) keeps an
/// internal `Mutex` and is served with `--parallel 1`, which is honest rather than silently
/// serialising a server the user asked to parallelise.
pub trait ChatGenerator: Send + Sync {
    /// Run one chat turn.
    ///
    /// * `tools` is the request's `tools` array as a borrowed [`serde_json::Value`] — passed by
    ///   reference so the generator parses the ONE it was already given instead of a
    ///   `Value`→string→`Value` round-trip.
    /// * `cancel` is a PER-REQUEST abort latch. The server sets it when the client hangs up
    ///   (streaming or not) or the request deadline fires; the generator must poll it in its
    ///   prefill AND decode loops and stop promptly so the GPU slot is freed rather than held to
    ///   `max_tokens`. An `Arc` so the generator can keep it for the whole call — a deadline that
    ///   fires during prefill comes before any piece, so a copy made from a streaming callback is
    ///   too late. It is ORed with the process-wide shutdown latch, never a replacement for it.
    /// * Returns a [`ChatOutcome`] carrying the finish reason AND the real prompt/completion token
    ///   counts so the handler can populate `usage` truthfully.
    /// * A request whose prompt does not fit the context should fail with a
    ///   [`ContextLengthExceeded`] error. The server answers it as a `400` on a non-streaming
    ///   request and as a terminal SSE error frame carrying the same typed error on a streaming one
    ///   (the `200` is already sent by then), so the client can act on it rather than retry it.
    fn chat(
        &self,
        messages: &[ChatMessage],
        tools: Option<&serde_json::Value>,
        tool_choice: Option<&str>,
        params: &GenParams,
        cancel: &Arc<AtomicBool>,
        on_delta: &mut dyn FnMut(Delta),
    ) -> anyhow::Result<ChatOutcome>;

    /// Continue `prompt` as raw text — no chat template, no reasoning/tool splitting — streaming the
    /// decoded pieces to `on_text`. Backs `/v1/completions`; `cancel` and the return value behave as
    /// in [`chat`](Self::chat). A prompt that comes to no tokens should fail with
    /// [`ParamError::empty_prompt`], which the server answers as a `400` naming `prompt`, and an
    /// over-long one with a [`ContextLengthExceeded`] naming `prompt`.
    ///
    /// Default: the model cannot serve raw completions, which the server answers as a `400`
    /// naming `model` rather than a `500` that reads as a server fault.
    fn complete(
        &self,
        _prompt: &str,
        _params: &GenParams,
        _cancel: &Arc<AtomicBool>,
        _on_text: &mut dyn FnMut(&str),
    ) -> anyhow::Result<ChatOutcome> {
        Err(ParamError {
            param: "model",
            message: "this model does not support text completions".into(),
        }
        .into())
    }

    /// `prompt`'s token count and the model's usable prompt budget, counted before a slot is
    /// taken so an over-long raw completion is refused instead of queued. `None` for a backend
    /// that cannot count a raw prompt without generating it — its generator still reports the
    /// overflow, and the server answers that as the same `400`.
    fn prepare_completion(&self, _prompt: &str) -> anyhow::Result<Option<(u32, Option<u32>)>> {
        Ok(None)
    }

    /// [`complete`](Self::complete) with per-token log probabilities. Default: refuse a request that
    /// asked for them rather than return text without the promised data; backends that support the
    /// dense seam override it. `on_text` still receives the generated text.
    fn complete_with_logprobs(
        &self,
        prompt: &str,
        params: &GenParams,
        cancel: &Arc<AtomicBool>,
        on_text: &mut dyn FnMut(&str),
        _on_logprob: &mut dyn FnMut(infr_chat::TokenLogprob),
    ) -> anyhow::Result<ChatOutcome> {
        if params.logprobs {
            return Err(ParamError {
                param: "logprobs",
                message: "logprobs: returning log probabilities is not supported by this backend"
                    .into(),
            }
            .into());
        }
        self.complete(prompt, params, cancel, on_text)
    }

    /// Where this generator runs and how much room it has, read fresh on each call, for
    /// `GET /status` and the device gauges in `/metrics`. Report `None` for what the backend
    /// cannot see rather than a placeholder. It must not wait on a generation: both routes call it
    /// while requests are running.
    fn status(&self) -> GeneratorStatus;

    /// Has the backend under this generator failed for good, so that every later request on it
    /// errors until the process restarts (a Vulkan fence timeout or lost device)? `/health` turns
    /// 503 once any hosted generator says so. Must not wait on a generation. Default `false`: the
    /// CPU and Metal backends have no such state.
    fn poisoned(&self) -> bool {
        false
    }

    /// Does this backend produce log probabilities? Checked before the response headers so a
    /// request for them is a `400` naming the field, not a reply shaped as if it had them.
    fn supports_logprobs(&self) -> bool {
        false
    }

    /// How many token ids this generator's model has — the length of the logits row a
    /// `logit_bias` is applied to — so a request's `logit_bias` may name only ids below it. The
    /// server asks only for a request that carries a bias, and before the request reaches
    /// [`chat`](Self::chat), so a bad id is a `400` on a streaming request too, where the `200`
    /// goes out before generation starts. It is read on the request path, so return a value
    /// computed once rather than counting the vocabulary each time.
    fn vocab_size(&self) -> usize;

    /// Ready a request before it waits for a slot, and before a stream's `200` goes out: render
    /// its prompt, count it, build whatever it needs to generate, and hand all of that back as a
    /// [`PreparedRequest`] the server passes to [`chat_prepared`](Self::chat_prepared), so the
    /// work is done once per request.
    ///
    /// The server logs [`PreparedRequest::prompt_tokens`] on the arrival line and answers a
    /// prompt longer than [`PreparedRequest::context_length`] with `400 context_length_exceeded`
    /// — on a stream too, so the client gets a real `400` rather than a `200` and an error frame,
    /// and an over-long prompt never takes a slot. An error is answered before the request is
    /// queued, as [`chat`](Self::chat)'s would be: a [`ParamError`] or [`ContextLengthExceeded`]
    /// is a `400`, anything else a `500`.
    ///
    /// Never wait on a generation here: it runs while other requests generate. The default,
    /// `Ok(None)`, prepares nothing, and the server calls [`chat`](Self::chat) as it always has.
    fn prepare(
        &self,
        _messages: &[ChatMessage],
        _tools: Option<&serde_json::Value>,
        _tool_choice: Option<&str>,
        _params: &GenParams,
    ) -> anyhow::Result<Option<PreparedRequest>> {
        Ok(None)
    }

    /// Run a turn [`prepare`](Self::prepare) readied, with the same request it was prepared from.
    /// A generator that implements `prepare` implements this too; the default ignores `prepared`
    /// and calls [`chat`](Self::chat).
    #[expect(
        clippy::too_many_arguments,
        reason = "`chat`'s arguments plus what `prepare` made of them"
    )]
    fn chat_prepared(
        &self,
        prepared: PreparedRequest,
        messages: &[ChatMessage],
        tools: Option<&serde_json::Value>,
        tool_choice: Option<&str>,
        params: &GenParams,
        cancel: &Arc<AtomicBool>,
        on_delta: &mut dyn FnMut(Delta),
    ) -> anyhow::Result<ChatOutcome> {
        drop(prepared);
        self.chat(messages, tools, tool_choice, params, cancel, on_delta)
    }
}

/// A request a [`ChatGenerator`] has readied in [`prepare`](ChatGenerator::prepare): what the
/// server reads before queueing it, plus the generator's own state for
/// [`chat_prepared`](ChatGenerator::chat_prepared), which the server carries without looking at.
pub struct PreparedRequest {
    /// The rendered prompt, in tokens, exactly as generation will see it.
    pub prompt_tokens: u32,
    /// The longest prompt the model accepts — what OpenAI's error calls the model's "maximum
    /// context length". `None` when the generator has no fixed limit or does not know it yet.
    pub context_length: Option<u32>,
    state: Box<dyn std::any::Any + Send>,
}

impl PreparedRequest {
    /// A prepared request carrying `state` for the generator that made it.
    pub fn new(
        prompt_tokens: u32,
        context_length: Option<u32>,
        state: impl std::any::Any + Send,
    ) -> Self {
        Self {
            prompt_tokens,
            context_length,
            state: Box::new(state),
        }
    }

    /// The state [`Self::new`] was given, or `None` when it is not a `T` — a request prepared by
    /// another generator, which the caller then treats as unprepared.
    pub fn into_state<T: std::any::Any>(self) -> Option<T> {
        self.state.downcast::<T>().ok().map(|b| *b)
    }
}

impl std::fmt::Debug for PreparedRequest {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("PreparedRequest")
            .field("prompt_tokens", &self.prompt_tokens)
            .field("context_length", &self.context_length)
            .finish_non_exhaustive()
    }
}

/// One turn on `engine`: through [`ChatGenerator::chat_prepared`] when the request was prepared,
/// else [`ChatGenerator::chat`].
#[expect(
    clippy::too_many_arguments,
    reason = "it forwards `chat_prepared`'s arguments unchanged"
)]
fn generate(
    engine: &dyn ChatGenerator,
    prepared: Option<PreparedRequest>,
    messages: &[ChatMessage],
    tools: Option<&serde_json::Value>,
    tool_choice: Option<&str>,
    params: &GenParams,
    cancel: &Arc<AtomicBool>,
    on_delta: &mut dyn FnMut(Delta),
) -> anyhow::Result<ChatOutcome> {
    match prepared {
        Some(p) => engine.chat_prepared(p, messages, tools, tool_choice, params, cancel, on_delta),
        None => engine.chat(messages, tools, tool_choice, params, cancel, on_delta),
    }
}

/// What one [`ChatGenerator::chat`] call produced: why it ended, plus the real token counts the
/// handler needs for a truthful `usage` block (`total = prompt + completion`). Counts are what the
/// generator actually tokenized/emitted — never a `content.len()/4` estimate.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ChatOutcome {
    pub finish: Finish,
    /// The WHOLE prompt, including any part served from a KV prefix cache — OpenAI's
    /// `usage.prompt_tokens`, which clients budget context and cost from.
    pub prompt_tokens: u32,
    pub completion_tokens: u32,
    /// How many of `prompt_tokens` were reused from a KV prefix cache rather than prefilled
    /// (`usage.prompt_tokens_details.cached_tokens`). `0` for a generator with no prefix cache.
    pub cached_tokens: u32,
}

/// The request's prompt does not fit the model's context. A [`ChatGenerator`] returns it (as the
/// `anyhow` error) so the server can answer `400` with OpenAI's `context_length_exceeded` code:
/// OpenAI clients retry a `5xx` unchanged, but treat this code as final and shorten the
/// conversation instead.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ContextLengthExceeded {
    /// What the client is told: which counts did not fit.
    pub message: String,
}

impl ContextLengthExceeded {
    /// A prompt of `prompt_tokens` that is longer than `context_length`, in OpenAI's own wording
    /// (client-side error mappers match on it). `input` names the request field the prompt came
    /// from: `messages` on the chat route, `prompt` on `/v1/completions`.
    pub fn prompt_too_long(input: &str, context_length: usize, prompt_tokens: usize) -> Self {
        Self {
            message: format!(
                "This model's maximum context length is {context_length} tokens. However, your \
                 {input} resulted in {prompt_tokens} tokens. Please reduce the length of the \
                 {input}."
            ),
        }
    }

    /// A prompt of `prompt_tokens` that fits, but not with the `reply_tokens` the reply was given
    /// room for, in the same wording. Lowering the reply budget is suggested only when
    /// `can_lower_reply`: a budget the client never chose, or one of zero, is nothing it can
    /// lower. `input` is as for [`Self::prompt_too_long`].
    pub fn reply_too_long(
        input: &str,
        context_length: usize,
        prompt_tokens: usize,
        reply_tokens: usize,
        can_lower_reply: bool,
    ) -> Self {
        let advice = if can_lower_reply {
            format!("Please reduce the length of the {input} or completion.")
        } else {
            format!("Please reduce the length of the {input}.")
        };
        Self {
            message: format!(
                "This model's maximum context length is {context_length} tokens. However, you \
                 requested {} tokens ({prompt_tokens} in the {input}, {reply_tokens} in the \
                 completion). {advice}",
                prompt_tokens + reply_tokens
            ),
        }
    }
}

impl std::fmt::Display for ContextLengthExceeded {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(&self.message)
    }
}

impl std::error::Error for ContextLengthExceeded {}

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

/// Start the OpenAI-compatible server bound to `addr`, serving `engine` under `model_id` with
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

/// Bind + run the axum server over a fully-built [`AppState`] (single- or multi-model). The one
/// place the listener, the graceful-shutdown latch, and `axum::serve` live.
async fn serve_state(mut state: AppState, addr: SocketAddr) -> anyhow::Result<()> {
    host::check_allowed_hosts(&state.cfg)?;
    check_prefix_cache_partition(&state.cfg)?;
    let n_models = state.models.len();
    let listener = tokio::net::TcpListener::bind(addr).await?;
    // The bound address, not the requested one: with port 0 only the listener knows the port a
    // client's `Host` will name.
    state.bind = Some(listener.local_addr()?);
    // The periodic throughput reporter, unless `serve.stats_interval_secs` is 0. It reads the
    // SAME shutdown latch the drain path does, and it is aborted here as well: whichever way the
    // server ends, no task is left ticking.
    let reporter = stats_interval(&state.cfg)
        .map(|period| tokio::spawn(stats_reporter(state.clone(), period)));
    let router = build_router(state);
    tracing::info!(%addr, %n_models, "infr-server listening");
    let served = axum::serve(listener, router)
        .with_graceful_shutdown(shutdown_latched())
        .await;
    if let Some(h) = reporter {
        h.abort();
    }
    served?;
    Ok(())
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
/// Returns a [`Response`] rather than `Json<ModelsResponse>` purely so the 401 can share the body
/// shape the chat handler returns; the 200 body is byte-identical to what it has always been.
/// With auth DISABLED (the default) [`auth_gate`] returns `None` and this is the same open endpoint
/// as before — the localhost experience does not change.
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
