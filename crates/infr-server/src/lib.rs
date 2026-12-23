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
//! Two process-level limits bound a request: `serve.max_reply_tokens` (tokens per reply — see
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
    extract::{rejection::JsonRejection, DefaultBodyLimit, Request, State},
    http::{HeaderMap, StatusCode},
    middleware::{self, Next},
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
use subtle::ConstantTimeEq;
use tokio::sync::Semaphore;

mod chat;
mod completions;
mod host;
mod logprobs;
mod metrics;
mod oai;
mod request;
mod runner;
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

use chat::chat_completions_handler;
use oai::{
    body_rejection, dto_to_engine, error_body, error_response, invalid_request, json_error,
    make_id, param_error, request_error_body, sse_error_event, tool_call_id, unix_ts, CHAT_INPUT,
};
use request::{
    minus_one_is_unset, tool_choice_str, validate_tool_choice, validate_tools, whole_number,
    whole_or_absent, MAX_TOP_LOGPROBS,
};
use runner::{prepare_bounded, run_streamed, run_unary, ReqCtx, RequestDeadline};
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
/// turn-taking. It used to be `&mut self` behind an `Arc<Mutex<_>>` the handlers held for an ENTIRE
/// generation, which meant request #2 waited for request #1 to finish — head-of-line blocking, no
/// parallelism. An implementation that genuinely cannot run concurrently (CPU / Metal / diffusion
/// today) keeps an internal `Mutex` and is served with `--parallel 1`, which is honest rather than
/// silently serialising a server the user asked to parallelise.
pub trait ChatGenerator: Send + Sync {
    /// Run one chat turn.
    ///
    /// * `tools` is the request's `tools` array as a borrowed [`serde_json::Value`] — passed by
    ///   reference so the generator parses the ONE it was already given instead of a
    ///   `Value`→string→`Value` round-trip (see audit finding 6).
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
// App state
// ---------------------------------------------------------------------------

/// One hosted model: its wire id, its generator, and its OWN admission semaphore.
///
/// `engine` is an `Option<Arc<dyn ChatGenerator>>` so an entry can exist without a live model (the
/// headless test/`/v1/models` state). It is an `Arc`, NOT an `Arc<Mutex<_>>`: generation runs
/// concurrently and the generator synchronises itself (see [`ChatGenerator`]'s `&self` contract).
///
/// `slots` is PER-MODEL admission control — one permit per KV slot (`--parallel N`). A request
/// takes a permit for the whole of its generation and returns it at the end, so at most N generate
/// concurrently on THAT model and the N+1'th QUEUES (tokio's semaphore is FIFO) rather than being
/// rejected. Per-model (not global) is the point of the multi-model server: a model on the discrete
/// GPU and a model on the iGPU each admit their own N independently — one busy model never starves
/// another that lives on a different device.
#[derive(Clone)]
struct ModelEntry {
    id: Arc<str>,
    engine: Option<Arc<dyn ChatGenerator>>,
    slots: Arc<Semaphore>,
    /// How many permits `slots` was created with (`--parallel N`, floored at 1). `Semaphore` reports
    /// how many are AVAILABLE but not how many exist, and occupancy is the difference — so the
    /// capacity has to be remembered here or the periodic line cannot say `2/4`.
    capacity: usize,
    /// Admission to [`ChatGenerator::prepare`], with as many permits as `slots`. Preparation —
    /// template render, tokenization, grammar compile — runs on a blocking thread before a request
    /// queues for a slot, so without a bound a burst of requests would be that many threads
    /// competing with generation. The model can generate no more than `capacity` requests at
    /// once, so preparing more than that at once only prepares work that must wait anyway.
    prepares: Arc<Semaphore>,
}

impl ModelEntry {
    fn new(id: &str, engine: Option<Arc<dyn ChatGenerator>>, n_parallel: usize) -> Self {
        let capacity = n_parallel.max(1);
        Self {
            id: Arc::from(id),
            engine,
            slots: Arc::new(Semaphore::new(capacity)),
            capacity,
            prepares: Arc::new(Semaphore::new(capacity)),
        }
    }

    /// Slot permits held right now: what the semaphore is NOT handing out, which is exactly the
    /// set of this model's generations in flight.
    fn busy(&self) -> usize {
        self.capacity - self.slots.available_permits().min(self.capacity)
    }
}

/// Shared server state — a non-empty, ordered set of hosted `ModelEntry`s. A request is routed to
/// the entry whose `id` matches its `model` field; an unknown/empty `model` falls to the DEFAULT
/// (the first entry). The single-model server is just the one-entry case, so its behaviour — and the
/// hot path — is byte-identical to before this became multi-model.
#[derive(Clone)]
pub struct AppState {
    /// Invariant: non-empty. `models[0]` is the default route.
    models: Arc<Vec<ModelEntry>>,
    /// The resolved process configuration. The handler reads `serve.api_keys` and
    /// `serve.max_reply_tokens` off it instead of the environment; it is an EXPLICIT constructor
    /// parameter on every entry point that can host a real model, so an embedder cannot silently
    /// end up with auth disabled by forgetting to pass one.
    cfg: Arc<Config>,
    /// Server-wide request/throughput counters (B10). Shared with the periodic reporter task
    /// [`stats_reporter`] that `serve_state` spawns; a state built for tests simply has no reporter
    /// draining it.
    stats: Arc<ServeStats>,
    /// When this state was built, for `/status`'s uptime.
    started: Instant,
    /// The address the listener is bound to, which the `Host` check (`host::host_gate`) reads.
    /// `None` for a router served some other way, which is then checked only when
    /// `serve.allowed_hosts` is set.
    bind: Option<SocketAddr>,
}

impl AppState {
    /// Wrap a single loaded generator for production use with `n_parallel` concurrent slots — the
    /// single-model server (the overwhelming common case). Equivalent to a one-entry
    /// [`multi`](Self::multi).
    pub fn new(
        generator: Arc<dyn ChatGenerator>,
        model_id: impl Into<String>,
        n_parallel: usize,
        cfg: Arc<Config>,
    ) -> Self {
        Self {
            models: Arc::new(vec![ModelEntry::new(
                &model_id.into(),
                Some(generator),
                n_parallel,
            )]),
            cfg,
            stats: Arc::default(),
            started: Instant::now(),
            bind: None,
        }
    }

    /// Host SEVERAL models at once, each with its OWN generator and per-model slot count. Each
    /// `(model_id, generator, n_parallel)` becomes a routable entry; the FIRST is the default route
    /// (used for a request with an unknown or empty `model`). This is the multi-device host: pass a
    /// generator pinned to each physical GPU and the server routes by model name — see `infr multi`.
    ///
    /// Panics if `entries` is empty (the state invariant is a non-empty model set); the CLI never
    /// calls it with none.
    pub fn multi(entries: Vec<(String, Arc<dyn ChatGenerator>, usize)>, cfg: Arc<Config>) -> Self {
        assert!(
            !entries.is_empty(),
            "AppState::multi needs at least one model"
        );
        let models = entries
            .into_iter()
            .map(|(id, gen, n)| ModelEntry::new(&id, Some(gen), n))
            .collect();
        Self {
            models: Arc::new(models),
            cfg,
            stats: Arc::default(),
            started: Instant::now(),
            bind: None,
        }
    }

    /// No-engine state — for /health, /v1/models, and serialisation tests. Takes the config too,
    /// so an auth/cap test drives `serve.*` through a `Config` value rather than the environment
    /// (R7).
    pub fn headless(model_id: impl Into<String>, cfg: Arc<Config>) -> Self {
        Self {
            models: Arc::new(vec![ModelEntry::new(&model_id.into(), None, 1)]),
            cfg,
            stats: Arc::default(),
            started: Instant::now(),
            bind: None,
        }
    }

    /// Does any hosted model sit on a poisoned backend (see [`ChatGenerator::poisoned`])?
    fn any_poisoned(&self) -> bool {
        self.models
            .iter()
            .any(|m| m.engine.as_ref().is_some_and(|e| e.poisoned()))
    }

    /// KV slot occupancy across every hosted model: `(busy, total)` permits.
    fn slot_occupancy(&self) -> (u64, u64) {
        self.models.iter().fold((0, 0), |(busy, total), m| {
            (busy + m.busy() as u64, total + m.capacity as u64)
        })
    }

    /// Route a request's `model` field to a hosted entry: an exact id match, else the default
    /// (first) entry — mirroring OpenAI servers, which never 404 on the model name. Returns a clone
    /// of the entry's `Arc` handles (cheap) so the caller owns them across the `spawn_blocking`.
    fn route(&self, requested: &str) -> ModelEntry {
        self.models
            .iter()
            .find(|m| &*m.id == requested)
            .unwrap_or(&self.models[0])
            .clone()
    }
}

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

/// [`auth_gate`] as a layer, for the route that takes a body. A handler's extractors all run
/// before its first statement, so a check inside the handler comes AFTER the JSON body has been
/// buffered and parsed; an unauthenticated client could make the server do that work up to the
/// body limit, or hold the request open by never finishing its body. As a layer it runs on the
/// headers alone.
async fn require_auth(State(state): State<AppState>, req: Request, next: Next) -> Response {
    if let Some(denied) = auth_gate(&state.cfg, req.headers()) {
        return denied;
    }
    next.run(req).await
}

// ---------------------------------------------------------------------------
// Server entry point
// ---------------------------------------------------------------------------

/// Start the OpenAI-compatible server bound to `addr`, serving `engine` under `model_id` with
/// `n_parallel` concurrent generation slots (`--parallel N`).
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
    // The periodic throughput reporter (B10), unless `serve.stats_interval_secs` is 0. It reads the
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
/// A POLL (50 ms) rather than `tokio::signal::ctrl_c`, on purpose: the CLI already owns SIGINT and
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
/// behind it, which private fine-tune is loaded) — that is reconnaissance, and it used to be free.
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

/// Default ceiling for `max_tokens`/`max_completion_tokens` when `INFR_SERVE_MAX_REPLY_TOKENS` is
/// unset — generous (128k) but finite, so one request cannot pin a slot for an absurd budget.
const DEFAULT_MAX_REPLY_TOKENS: u32 = 131_072;

/// The configured `max_tokens` ceiling: `serve.max_reply_tokens` (`INFR_SERVE_MAX_REPLY_TOKENS`) if
/// a positive integer, else [`DEFAULT_MAX_REPLY_TOKENS`]. Read per-request off the borrowed
/// `Config` the [`AppState`] owns (this used to be a per-request `std::env::var`).
///
/// The `> 0` guard stays HERE, at the accessor (R5): the env layer already drops a non-positive
/// `INFR_SERVE_MAX_REPLY_TOKENS`, but a config FILE can name the same field, and "must be a
/// positive integer, else the default" is this knob's grammar whatever layer supplied it.
fn max_reply_tokens(cfg: &Config) -> u32 {
    let cap = cfg.serve.max_reply_tokens;
    if cap > 0 {
        cap
    } else {
        DEFAULT_MAX_REPLY_TOKENS
    }
}

/// Clamp an explicit `max_tokens` to `cap`. `None` (unset) passes through untouched — the generator
/// keeps applying its own `INFR_MAX_NEW` default, so behaviour is unchanged for requests that don't
/// ask for a budget. Only an absurdly large EXPLICIT value is capped (audit finding 5).
fn clamp_max_tokens(requested: Option<u32>, cap: u32) -> Option<u32> {
    requested.map(|v| v.min(cap))
}

/// The configured request body limit: `serve.max_body_bytes` if positive, else the default (the
/// env layer drops a zero, and this guard gives a config FILE's zero the same meaning).
fn max_body_bytes(cfg: &Config) -> usize {
    let n = match cfg.serve.max_body_bytes {
        0 => Config::default().serve.max_body_bytes,
        n => n,
    };
    usize::try_from(n).unwrap_or(usize::MAX)
}

/// The configured SSE keep-alive interval, or `None` when `serve.sse_keepalive_secs` is `0`.
fn sse_keep_alive(cfg: &Config) -> Option<Duration> {
    let secs = cfg.serve.sse_keepalive_secs;
    (secs > 0).then(|| Duration::from_secs(secs).min(MAX_SSE_KEEPALIVE))
}

/// The longest keep-alive interval honoured. axum arms the timer as `Instant::now() + interval`,
/// which panics on overflow for an interval near `u64::MAX` seconds; a quiet stream is never
/// worth keeping open longer than this anyway.
const MAX_SSE_KEEPALIVE: Duration = Duration::from_secs(24 * 60 * 60);

/// The configured per-request wall-clock deadline, or `None` for "unbounded" — which is the
/// DEFAULT (`serve.request_timeout_secs` = 0) and today's behaviour.
///
/// `0` and unset are the same thing on purpose: the knob's whole grammar is "seconds, or 0 for no
/// deadline", so an operator can disarm a deadline a config file set by exporting
/// `INFR_REQUEST_TIMEOUT_SECS=0` — a `None`-only spelling could not express that from the
/// environment (see the env layer's note on why this knob is NOT `.filter(|v| v > 0)`).
///
/// Why a deadline exists at all: nothing else bounds how long one request may occupy a `--parallel`
/// slot. `max_reply_tokens` bounds TOKENS, and its 128k default is many hours on a slow model. Why
/// it is OFF by default: firing mid-generation truncates a legitimate long reply, and only the
/// operator knows their model's token rate.
fn request_timeout(cfg: &Config) -> Option<Duration> {
    let secs = cfg.serve.request_timeout_secs;
    (secs > 0).then(|| Duration::from_secs(secs))
}

/// Optional bearer-token gate. `keys` is the configured API keys (`INFR_API_KEYS`), empty when auth
/// is DISABLED — in which case every request is allowed (default; preserves existing localhost
/// usage). When keys ARE configured, the request must carry `Authorization: Bearer <key>` with a
/// token that matches one of them (audit finding 5); the answer is the matching key's position in
/// `keys`, which is what names the key's tenant, or `None` for a refusal.
///
/// The token comparison is CONSTANT TIME ([`subtle::ConstantTimeEq`]), not `==`. `str`/`[u8]`
/// equality bails out at the first differing byte, so the time to answer a request grows with how
/// many leading bytes of the key the attacker guessed right. Against a server reachable over a
/// network that is a byte-at-a-time oracle: guess byte 0 (256 tries), keep the value that answers
/// measurably slower, move to byte 1 — the key falls in time linear in its length instead of
/// exponential. `ct_eq` folds `|=` over the XOR of every byte pair and only then collapses the
/// accumulator to a `Choice`, so the answer costs the same whether the token differs in the first
/// byte or the last. It is used rather than a hand-rolled loop because "no early exit" also has to
/// survive the optimizer, which is exactly what `subtle` is written (and volatile-fenced) to do.
/// Every key is compared, and the first match kept, so which key matched does not change how many
/// comparisons ran.
///
/// LENGTH IS STILL LEAKED — `ct_eq` short-circuits when the slices differ in length, so a wrong
/// token of the wrong length is rejected faster than a wrong token of the right one. That is an
/// ACCEPTED trade, not an oversight: an attacker learns only how many bytes to send, which does
/// not narrow the search of the CONTENT in any useful way (a 32-byte random key still has 32 bytes
/// of entropy to guess), and the alternatives — hashing both sides first, or padding to a fixed
/// buffer — buy nothing an operator can spend. What must not leak is a per-byte signal, and that
/// is what the fold removes.
fn matching_key(keys: &[&str], auth_header: Option<&str>) -> Option<usize> {
    let tok = auth_header
        .and_then(|h| h.split_once(' '))
        .filter(|(scheme, _)| scheme.eq_ignore_ascii_case("bearer"))
        .map(|(_, rest)| rest.trim())?;
    keys.iter().enumerate().fold(None, |found, (i, key)| {
        let hit = bool::from(tok.as_bytes().ct_eq(key.as_bytes()));
        found.or_else(|| hit.then_some(i))
    })
}

/// The `Authorization` header's value, when it is text.
fn authorization(headers: &HeaderMap) -> Option<&str> {
    headers.get("authorization").and_then(|v| v.to_str().ok())
}

/// The optional bearer gate every PROTECTED route runs first: `Some(401)` when the request must be
/// refused, `None` when it may proceed.
///
/// Enforced ONLY when `serve.api_keys` (`INFR_API_KEYS`) configures a key; with none this returns
/// `None` for everything, so the default localhost server stays open exactly as it was.
///
/// It exists as ONE function because the gate is a policy, not a line of handler code: when
/// `/v1/models` was left ungated, an unauthenticated caller could still enumerate every hosted
/// model id off a server whose operator had set a key. A second handler spelling the check inline
/// is how that happens again, and a third would drift on the message or the status. The 401 body is
/// the shared [`error_body`] envelope, so it deserializes the same as every other failure this
/// server reports.
///
/// `/health` deliberately does NOT call this — see [`health_handler`].
fn auth_gate(cfg: &Config, headers: &HeaderMap) -> Option<Response> {
    let keys = configured_api_keys(cfg);
    if keys.is_empty() {
        return None;
    }
    // OpenAI's own 401: the request is at fault (`invalid_request_error`), not the server.
    matching_key(&keys, authorization(headers))
        .is_none()
        .then(|| {
            invalid_request(
                StatusCode::UNAUTHORIZED,
                None,
                Some("invalid_api_key"),
                "missing or invalid Authorization bearer token".into(),
            )
        })
}

/// The tenant a request that passed [`auth_gate`] belongs to: the position of its key among the
/// configured ones when `serve.prefix_cache_per_key` is on, otherwise `None` — the one prefix
/// cache every request shares. `None` as well when no key is configured, which
/// [`check_prefix_cache_partition`] refuses at startup with the setting on.
fn request_tenant(cfg: &Config, headers: &HeaderMap) -> Option<u32> {
    if !cfg.serve.prefix_cache_per_key {
        return None;
    }
    matching_key(&configured_api_keys(cfg), authorization(headers))
        .and_then(|i| u32::try_from(i).ok())
}

/// Refuse to start with `serve.prefix_cache_per_key` on and no API key: the cache is partitioned
/// per key, and with none every request would share one partition — the setting would look on and
/// do nothing.
pub(crate) fn check_prefix_cache_partition(cfg: &Config) -> anyhow::Result<()> {
    if cfg.serve.prefix_cache_per_key && configured_api_keys(cfg).is_empty() {
        anyhow::bail!(
            "serve.prefix_cache_per_key (INFR_SERVE_PREFIX_CACHE_PER_KEY) needs at least one key \
             in serve.api_keys (INFR_API_KEYS): the prefix cache is partitioned per API key, and \
             with no key there is nothing to partition by"
        );
    }
    Ok(())
}

/// The configured API keys, empty when `serve.api_keys` is unset, empty or holds only empty
/// entries — auth disabled.
///
/// Dropping the empty entries is load-bearing: `INFR_API_KEYS=` means "no auth", not "auth with the
/// empty key". The env layer already maps an empty value to `Some(None)`; the filter is kept here
/// as well so a config FILE saying `api_keys = [""]` means the same thing, and so an empty entry
/// among real keys never matches an empty bearer token.
fn configured_api_keys(cfg: &Config) -> Vec<&str> {
    cfg.serve
        .api_keys
        .iter()
        .flatten()
        .map(String::as_str)
        .filter(|k| !k.is_empty())
        .collect()
}

// ---------------------------------------------------------------------------
// Tests
// ---------------------------------------------------------------------------

#[cfg(test)]
#[path = "lib_tests.rs"]
mod tests;
