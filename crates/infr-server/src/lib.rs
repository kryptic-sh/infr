//! OpenAI-compatible HTTP server (axum + SSE). Talks only to `infr-engine` — never the GPU.
//!
//! Reference for the wire mapping (streaming, `reasoning_content`, tool_calls): the working
//! shim at `~/Projects/scratch/dgemma-openai-server.py`. See docs/architecture.md.
//!
//! Routes (`auth` = gated by `serve.api_keys` when any is configured — see `auth_gate`):
//!   GET  /health                -> 200 OK, or 503 once a backend is poisoned           (open)
//!   GET  /v1/models             -> { object: "list", data: [{ id, object, owned_by }] } (auth)
//!   GET  /metrics               -> Prometheus text exposition (see `metrics`)          (auth)
//!   GET  /status                -> JSON: per-model backend, device, ctx, slots, memory (auth)
//!   POST /v1/chat/completions   -> chat.completion | SSE chat.completion.chunk stream   (auth)
//!   POST /v1/completions        -> text_completion | SSE text_completion stream (raw prompt, no template) (auth)
//!
//! Two process-level limits bound a request: `serve.max_tokens_cap` (tokens per reply — see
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
    extract::{rejection::JsonRejection, DefaultBodyLimit, Extension, Request, State},
    http::{HeaderMap, StatusCode},
    middleware::{self, Next},
    response::{
        sse::{Event, KeepAlive, Sse},
        IntoResponse, Response,
    },
    routing::{get, post},
    Json, Router,
};
use infr_core::config::{Config, TEMPERATURE_RANGE, TOP_P_RANGE};
use infr_engine::{ChatMessage, Delta, ToolCall};
use infr_plat::socket::ActivatedListener;
use serde::{Deserialize, Serialize};
use subtle::ConstantTimeEq;
use tokio::sync::Semaphore;

mod completions;
mod host;
mod idle;
mod logprobs;
mod metrics;
mod status;

#[cfg(test)]
mod idle_tests;
// `tokio::net::UnixListener`/`UnixStream` do not exist on Windows.
#[cfg(all(test, unix))]
mod uds_tests;

pub use logprobs::{ChatLogprobs, ChatTokenLogprob, ChatTokenLogprobAlt, LogprobStops, TokenText};
pub use status::{DeviceMemory, GeneratorStatus};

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
            Finish::Stop => "stop",
            Finish::Length => "length",
            Finish::ToolCalls => "tool_calls",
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
        _on_logprob: &mut dyn FnMut(infr_engine::TokenLogprob),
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
    #[allow(clippy::too_many_arguments)]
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
#[allow(clippy::too_many_arguments)]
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
// Request DTOs
// ---------------------------------------------------------------------------

/// Top-level chat completion request (OpenAI wire format).
///
/// Unknown fields are IGNORED (no `deny_unknown_fields`) — an OpenAI client sending `user`,
/// `logprobs: false`, … must not 400. Known-but-invalid VALUES do 400, via
/// [`GenParams::from_request`], and so do the known fields asking for a feature the server does
/// not have (`n > 1`), rather than being answered as if they had been honoured.
#[derive(Debug, Deserialize)]
pub struct ChatRequest {
    pub model: String,
    pub messages: Vec<ChatMessageDto>,
    #[serde(default)]
    pub stream: bool,
    #[serde(default)]
    pub tools: Option<serde_json::Value>,
    /// OpenAI `tool_choice`: `"auto"` | `"required"` | `"none"` | `{"type":"function","function":
    /// {"name":..}}`. Normalised to a string (the function name for a named choice) by `tool_choice_str`.
    #[serde(default)]
    pub tool_choice: Option<serde_json::Value>,
    /// `-1` means "not set": the server's default reply budget (`sampling.max_new`), NOT
    /// llama.cpp's `n_predict: -1` "until the context is full" — an unbounded reply is what the
    /// default budget exists to prevent.
    #[serde(default, deserialize_with = "minus_one_is_unset")]
    pub max_tokens: Option<u32>,
    /// OpenAI's rename of `max_tokens`. Preferred when both are present.
    #[serde(default, deserialize_with = "minus_one_is_unset")]
    pub max_completion_tokens: Option<u32>,
    #[serde(default)]
    pub temperature: Option<f32>,
    #[serde(default)]
    pub top_p: Option<f32>,
    /// Not in the OpenAI schema; llama.cpp/vLLM/Ollama all accept it and so do we.
    #[serde(default)]
    pub top_k: Option<i64>,
    #[serde(default, deserialize_with = "minus_one_is_unset")]
    pub seed: Option<u64>,
    /// `"\n"` or `["\n", "END"]` (OpenAI: up to 4).
    #[serde(default)]
    pub stop: Option<serde_json::Value>,
    #[serde(default)]
    pub presence_penalty: Option<f32>,
    #[serde(default)]
    pub frequency_penalty: Option<f32>,
    /// llama.cpp extension (1.0 = off): prompt-seeded over the last `repeat_last_n` tokens.
    #[serde(default)]
    pub repeat_penalty: Option<f32>,
    /// llama.cpp extension: how many recent tokens (prompt-seeded) `repeat_penalty` looks back
    /// over (`0` disables `repeat_penalty`; default 64). A raw value, as `n` and `top_logprobs`,
    /// so a non-integer or out-of-range value is a `400` naming `repeat_last_n`.
    #[serde(default)]
    pub repeat_last_n: Option<serde_json::Value>,
    /// llama.cpp/vLLM extension (0 = off): drop tokens less likely than `min_p` times the top one.
    #[serde(default)]
    pub min_p: Option<f32>,
    /// OpenAI `logit_bias`: `{"<token id>": bias}`. Kept as the client sent it so a malformed
    /// map is a `400` naming the parameter, not a body-parse failure.
    #[serde(default)]
    pub logit_bias: Option<LogitBiasArg>,
    /// OpenAI `n`: how many choices to return. Only one is supported. A raw value for the same
    /// reason as `logit_bias`; see [`GenParams::from_request`].
    #[serde(default)]
    pub n: Option<serde_json::Value>,
    /// OpenAI `logprobs`: include each generated token's log probability.
    #[serde(default)]
    pub logprobs: Option<bool>,
    /// OpenAI `top_logprobs`: how many most likely alternatives to include per token, 0..=20.
    /// Absent with `logprobs: true` means 20, as in llama.cpp. A raw value, as `n`.
    #[serde(default)]
    pub top_logprobs: Option<serde_json::Value>,
    /// OpenAI `stream_options`; only `include_usage` is read.
    #[serde(default)]
    pub stream_options: Option<StreamOptions>,
    /// OpenAI `response_format`, as sent; validated into [`GenParams::response_format`], so a
    /// malformed one is a `400` naming the field rather than a body rejection.
    #[serde(default)]
    pub response_format: Option<serde_json::Value>,
}

/// What the reply must look like — a validated OpenAI `response_format`. `{"type":"text"}`, like an
/// absent field, asks for nothing and never becomes a value.
///
/// Either kind is enforced by grammar: the reply CONTENT is one JSON value and nothing else, so a
/// generator runs it with the model's reasoning off. `json_schema.strict` is accepted and changes
/// nothing: the schema's keywords are enforced either way, and a keyword the grammar engine does
/// not implement is a `400` rather than dropped.
///
/// Also a `400`, for the schema and for each tool's `parameters` alike: a `$ref` that is not a
/// plain local pointer (`#` or `#/…`, no percent-encoding — `#/$defs/…` relative to a tool's
/// own `parameters` works), and any `$id`, `$anchor`, `$dynamicRef`/`$dynamicAnchor` or
/// `$recursiveRef`/`$recursiveAnchor`; a schema nested too deep (counting references followed),
/// with too many references or JSON values, or too many distinct `multipleOf` steps; a step too
/// fine or too large for the engine to match quickly, or two steps anywhere in one schema whose
/// combination would be (checked pairwise whether or not they meet, so a few schemas are refused
/// that could have compiled); and an integer bound the engine's arithmetic cannot hold.
///
/// The grammar is narrower than the schema in one respect, as llama.cpp's is: a number the schema
/// leaves unbounded is limited in magnitude and in fraction digits (infr-llama's `NUMBER_LIMIT`
/// and `NUMBER_STEP`, in its grammar module), and is not written in exponent form, so a model
/// cannot spin a digit string out to `max_tokens`. Where the schema's own shape prevents that the
/// number stays as the schema bounds it: in subschemas the engine intersects (`allOf`,
/// applicators beside sibling keywords, a property matching a pattern property, definitions
/// referenced from such places), and without the fraction limit where the range is narrower than
/// its step or the schema's own `multipleOf` cannot combine with it. Bounds, `multipleOf`,
/// `const` and `enum` the schema sets itself are kept. Strings, array lengths and nesting are not
/// bounded, as in llama.cpp.
#[derive(Debug, Clone, PartialEq)]
pub enum ResponseFormat {
    /// `{"type":"json_object"}`: one JSON object, of any shape.
    JsonObject,
    /// `{"type":"json_schema","json_schema":{"schema":{..}}}` — or llama.cpp's
    /// `{"type":"json_object","schema":{..}}` — one JSON value matching the schema. A
    /// `json_schema` without a schema (or with a `null` one) is any JSON value, the empty schema
    /// `{}`, as OpenAI and llama.cpp read it.
    JsonSchema(serde_json::Value),
}

impl ResponseFormat {
    /// The JSON schema the reply must match.
    pub fn schema(&self) -> serde_json::Value {
        match self {
            ResponseFormat::JsonObject => serde_json::json!({"type": "object"}),
            ResponseFormat::JsonSchema(schema) => schema.clone(),
        }
    }

    /// Validate a request's `response_format`: `Ok(None)` for none or `text`, a [`ParamError`]
    /// for a shape or `type` this server does not do.
    fn from_request(v: Option<&serde_json::Value>) -> Result<Option<Self>, ParamError> {
        let bad = |message: String| ParamError {
            param: "response_format",
            message,
        };
        let Some(v) = v.filter(|v| !v.is_null()) else {
            return Ok(None);
        };
        let kind = v
            .get("type")
            .and_then(serde_json::Value::as_str)
            .ok_or_else(|| bad("response_format must be an object with a string `type`".into()))?;
        // An absent or `null` schema is `None`; anything else must be a schema object.
        let schema_at = |v: Option<&serde_json::Value>, path: &str| match v {
            None | Some(serde_json::Value::Null) => Ok(None),
            Some(s) if s.is_object() => Ok(Some(s.clone())),
            _ => Err(bad(format!("{path} must be a JSON schema object"))),
        };
        match kind {
            "text" => Ok(None),
            "json_object" => Ok(Some(
                match schema_at(v.get("schema"), "response_format.schema")? {
                    Some(s) => Self::JsonSchema(s),
                    None => Self::JsonObject,
                },
            )),
            "json_schema" => {
                let wrapper = v.get("json_schema").filter(|j| !j.is_null());
                if wrapper.is_some_and(|j| !j.is_object()) {
                    return Err(bad("response_format.json_schema must be an object".into()));
                }
                let schema = schema_at(
                    wrapper.and_then(|j| j.get("schema")),
                    "response_format.json_schema.schema",
                )?;
                Ok(Some(Self::JsonSchema(
                    schema.unwrap_or_else(|| serde_json::json!({})),
                )))
            }
            other => Err(bad(format!(
                "response_format type must be \"text\", \"json_object\" or \"json_schema\", \
                 got {other:?}"
            ))),
        }
    }
}

/// A request's `logit_bias` as the client sent it: the object's entries in order with a repeated
/// key kept (a JSON object map would silently merge it), or the JSON type sent instead of an
/// object. `null` deserializes as an absent field.
#[derive(Debug, Clone)]
pub enum LogitBiasArg {
    Entries(Vec<(String, serde_json::Value)>),
    /// Not an object; the JSON type it was, for the `400`.
    NotAnObject(&'static str),
}

impl<'de> Deserialize<'de> for LogitBiasArg {
    fn deserialize<D: serde::Deserializer<'de>>(d: D) -> Result<Self, D::Error> {
        struct V;
        impl<'de> serde::de::Visitor<'de> for V {
            type Value = LogitBiasArg;

            fn expecting(&self, f: &mut std::fmt::Formatter) -> std::fmt::Result {
                f.write_str("a JSON value")
            }

            fn visit_map<A: serde::de::MapAccess<'de>>(
                self,
                mut m: A,
            ) -> Result<Self::Value, A::Error> {
                let mut entries = Vec::new();
                while let Some(entry) = m.next_entry::<String, serde_json::Value>()? {
                    entries.push(entry);
                }
                Ok(LogitBiasArg::Entries(entries))
            }

            fn visit_seq<A: serde::de::SeqAccess<'de>>(
                self,
                mut s: A,
            ) -> Result<Self::Value, A::Error> {
                while s.next_element::<serde::de::IgnoredAny>()?.is_some() {}
                Ok(LogitBiasArg::NotAnObject("array"))
            }

            fn visit_bool<E>(self, _: bool) -> Result<Self::Value, E> {
                Ok(LogitBiasArg::NotAnObject("boolean"))
            }

            fn visit_i64<E>(self, _: i64) -> Result<Self::Value, E> {
                Ok(LogitBiasArg::NotAnObject("number"))
            }

            fn visit_u64<E>(self, _: u64) -> Result<Self::Value, E> {
                Ok(LogitBiasArg::NotAnObject("number"))
            }

            fn visit_f64<E>(self, _: f64) -> Result<Self::Value, E> {
                Ok(LogitBiasArg::NotAnObject("number"))
            }

            fn visit_str<E>(self, _: &str) -> Result<Self::Value, E> {
                Ok(LogitBiasArg::NotAnObject("string"))
            }
        }
        d.deserialize_any(V)
    }
}

/// OpenAI `stream_options`. With `include_usage`, a streamed reply ends with one extra chunk that
/// carries `usage` and an empty `choices` array, just before `[DONE]`.
#[derive(Debug, Default, Deserialize)]
pub struct StreamOptions {
    #[serde(default)]
    pub include_usage: bool,
}

/// An optional integer field where `-1` means "not set". llama.cpp-style clients send `-1` for
/// `seed` (random) and `max_tokens` (no explicit budget); refusing it as a negative number would
/// turn those requests into a `400`. Any other negative value is still an error.
fn minus_one_is_unset<'de, D, T>(d: D) -> Result<Option<T>, D::Error>
where
    D: serde::Deserializer<'de>,
    T: TryFrom<u64>,
{
    use serde::de::Error;
    match Option::<i128>::deserialize(d)? {
        None | Some(-1) => Ok(None),
        Some(v) => u64::try_from(v)
            .ok()
            .and_then(|v| T::try_from(v).ok())
            .map(Some)
            .ok_or_else(|| D::Error::custom(format!("{v} is out of range (use -1 for unset)"))),
    }
}

/// The validated, per-request generation config handed to [`ChatGenerator::chat`]. `None` fields
/// mean "the request didn't say" — the generator leaves the process default (`INFR_TEMP` /
/// `INFR_TOP_K` / `INFR_TOP_P` / `INFR_MAX_NEW`) in charge for exactly those.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct GenParams {
    pub max_tokens: Option<u32>,
    pub temperature: Option<f32>,
    pub top_p: Option<f32>,
    pub top_k: Option<usize>,
    pub seed: Option<u64>,
    pub presence_penalty: Option<f32>,
    pub frequency_penalty: Option<f32>,
    pub repeat_penalty: Option<f32>,
    pub repeat_last_n: Option<usize>,
    pub min_p: Option<f32>,
    /// `(token id, bias)` pairs in ascending id order. Ids are checked against the model's
    /// vocabulary by [`check_vocab`](Self::check_vocab), which needs the routed generator.
    pub logit_bias: Vec<(u32, f32)>,
    /// OpenAI `logprobs`: include each generated token's log probability in the reply.
    pub logprobs: bool,
    /// How many most likely alternatives to include per token. `0` with `logprobs` on reports
    /// only the chosen token. Defaults to 20, OpenAI's upper bound, when `top_logprobs` is
    /// absent, matching llama.cpp.
    pub top_logprobs: usize,
    /// Already normalised: empty strings dropped (an empty stop would fire on the first token).
    pub stop: Vec<String>,
    /// `None` for free text. Not sampling, but the same "what this request asked for" the rest of
    /// this struct carries to the generator.
    pub response_format: Option<ResponseFormat>,
    /// Which client's prefix cache this request may use: the index of the API key it presented,
    /// when `serve.prefix_cache_per_key` is on; otherwise `None`, the one cache every request
    /// shares. An index, never the key, so nothing that logs or reports it can leak the token.
    pub tenant: Option<u32>,
    /// The reply is streamed. A streamed reply drops an incomplete UTF-8 tail the model ends on,
    /// as llama.cpp's does; a non-streamed one returns it as U+FFFD.
    pub stream: bool,
}

/// An OpenAI-shaped 400: `{"error":{"message":..,"type":"invalid_request_error","param":..}}`.
///
/// Also an error a [`ChatGenerator`] returns (as the `anyhow` error) for a request it cannot
/// honour — a `response_format` schema its grammar engine rejects, a constraint its backend cannot
/// apply: the server answers it as this `400` (a terminal error frame when streaming), not a `500`.
#[derive(Debug, Clone, PartialEq)]
pub struct ParamError {
    pub param: &'static str,
    pub message: String,
}

impl std::fmt::Display for ParamError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(&self.message)
    }
}

impl std::error::Error for ParamError {}

impl ParamError {
    /// A `/v1/completions` prompt that comes to no tokens at all — empty text on a model that adds
    /// no BOS — which leaves the model nothing to continue from.
    pub fn empty_prompt() -> Self {
        Self {
            param: "prompt",
            message: "prompt is empty; send at least one token of text".into(),
        }
    }
}

/// OpenAI's upper bound for `top_logprobs`.
const MAX_TOP_LOGPROBS: usize = 20;

/// Upper bound for `repeat_last_n`, matching llama.cpp's signed 32-bit window size.
const MAX_REPEAT_LAST_N: usize = i32::MAX as usize;

impl GenParams {
    /// Validate + normalise the request's sampling fields. Out-of-range values are a 400, NEVER a
    /// silent clamp and never a panic (OpenAI's own ranges: temperature 0..2, top_p 0..1,
    /// presence/frequency -2..2, logit_bias -100..100, at most 4 stop sequences; min_p 0..1).
    /// `n > 1` is a 400 too: the server returns one choice, and a reply shaped as if it had more
    /// would be wrong.
    pub fn from_request(req: &ChatRequest) -> Result<Self, ParamError> {
        let unsupported = |param: &'static str, what: &str| ParamError {
            param,
            message: format!("{param}: {what} is not supported by this server"),
        };
        match whole_number("n", req.n.as_ref())? {
            None | Some(1) => {}
            Some(n) if n < 1 => {
                return Err(ParamError {
                    param: "n",
                    message: format!("n must be >= 1, got {n}"),
                })
            }
            Some(n) => return Err(unsupported("n", &format!("returning {n} choices"))),
        }
        let logprobs = req.logprobs.unwrap_or(false);
        // llama.cpp's default when `logprobs` is true and `top_logprobs` is absent; an explicit 0
        // asks for the chosen token's probability and no alternatives.
        let top_logprobs = match whole_number("top_logprobs", req.top_logprobs.as_ref())? {
            None if logprobs => MAX_TOP_LOGPROBS,
            None | Some(0) => 0,
            Some(k) if k < 0 => {
                return Err(ParamError {
                    param: "top_logprobs",
                    message: format!("top_logprobs must be >= 0, got {k}"),
                })
            }
            Some(k) if k > MAX_TOP_LOGPROBS as i64 => {
                return Err(ParamError {
                    param: "top_logprobs",
                    message: format!("top_logprobs must be at most {MAX_TOP_LOGPROBS}, got {k}"),
                })
            }
            Some(k) => k as usize,
        };
        if top_logprobs > 0 && !logprobs {
            return Err(ParamError {
                param: "top_logprobs",
                message: "top_logprobs requires logprobs to be set to true".into(),
            });
        }

        let rng = |param: &'static str,
                   v: Option<f32>,
                   lo: f32,
                   hi: f32|
         -> Result<Option<f32>, ParamError> {
            match v {
                Some(x) if !x.is_finite() || x < lo || x > hi => Err(ParamError {
                    param,
                    message: format!("{param} must be between {lo} and {hi}, got {x}"),
                }),
                other => Ok(other),
            }
        };

        let top_k = match req.top_k {
            // 0 = "no top-k" in llama.cpp; negative is meaningless.
            Some(k) if k < 0 => {
                return Err(ParamError {
                    param: "top_k",
                    message: format!("top_k must be >= 0, got {k}"),
                })
            }
            Some(k) => match i32::try_from(k).ok().and_then(|v| usize::try_from(v).ok()) {
                Some(v) => Some(v),
                None => {
                    return Err(ParamError {
                        param: "top_k",
                        message: format!("top_k must be at most {}, got {k}", i32::MAX),
                    })
                }
            },
            None => None,
        };

        let stop = match &req.stop {
            None | Some(serde_json::Value::Null) => Vec::new(),
            Some(serde_json::Value::String(s)) => vec![s.clone()],
            Some(serde_json::Value::Array(a)) => {
                let mut v = Vec::with_capacity(a.len());
                for item in a {
                    match item.as_str() {
                        Some(s) => v.push(s.to_string()),
                        None => {
                            return Err(ParamError {
                                param: "stop",
                                message: "stop must be a string or an array of strings".into(),
                            })
                        }
                    }
                }
                v
            }
            Some(_) => {
                return Err(ParamError {
                    param: "stop",
                    message: "stop must be a string or an array of strings".into(),
                })
            }
        };
        if stop.len() > 4 {
            return Err(ParamError {
                param: "stop",
                message: format!("at most 4 stop sequences are supported, got {}", stop.len()),
            });
        }
        // An empty stop string would match at every position — drop it rather than dead-stop.
        let stop: Vec<String> = stop.into_iter().filter(|s| !s.is_empty()).collect();

        if let Some(p) = req.repeat_penalty {
            if !p.is_finite() || p <= 0.0 || !(1.0_f32 / p).is_finite() {
                return Err(ParamError {
                    param: "repeat_penalty",
                    message: format!(
                        "repeat_penalty must be finite and > 0 with a finite reciprocal, got {p}"
                    ),
                });
            }
        }

        let repeat_last_n = match whole_number("repeat_last_n", req.repeat_last_n.as_ref())? {
            None => None,
            Some(k) if k < 0 => {
                return Err(ParamError {
                    param: "repeat_last_n",
                    message: format!("repeat_last_n must be >= 0, got {k}"),
                })
            }
            Some(k) if k > MAX_REPEAT_LAST_N as i64 => {
                return Err(ParamError {
                    param: "repeat_last_n",
                    message: format!("repeat_last_n must be at most {MAX_REPEAT_LAST_N}, got {k}"),
                })
            }
            Some(k) => Some(k as usize),
        };

        let logit_bias = parse_logit_bias(req.logit_bias.as_ref())?;

        Ok(Self {
            // OpenAI renamed `max_tokens` -> `max_completion_tokens`; the new name wins.
            max_tokens: req.max_completion_tokens.or(req.max_tokens),
            temperature: rng(
                "temperature",
                req.temperature,
                *TEMPERATURE_RANGE.start(),
                *TEMPERATURE_RANGE.end(),
            )?,
            top_p: rng("top_p", req.top_p, *TOP_P_RANGE.start(), *TOP_P_RANGE.end())?,
            top_k,
            seed: req.seed,
            presence_penalty: rng("presence_penalty", req.presence_penalty, -2.0, 2.0)?,
            frequency_penalty: rng("frequency_penalty", req.frequency_penalty, -2.0, 2.0)?,
            repeat_penalty: req.repeat_penalty,
            repeat_last_n,
            min_p: rng("min_p", req.min_p, 0.0, 1.0)?,
            logit_bias,
            logprobs,
            top_logprobs,
            stop,
            response_format: ResponseFormat::from_request(req.response_format.as_ref())?,
            // Not the request's to say: the handler sets it from the key the request presented.
            tenant: None,
            stream: req.stream,
        })
    }

    /// The `logit_bias` ids against the routed model's vocabulary: an id at or past `vocab` names
    /// no token, so the request is a 400 rather than a bias that silently does nothing.
    pub fn check_vocab(&self, vocab: usize) -> Result<(), ParamError> {
        match self.logit_bias.iter().find(|&&(t, _)| t as usize >= vocab) {
            Some(&(t, _)) => Err(ParamError {
                param: "logit_bias",
                message: format!(
                    "logit_bias names token {t}, but the model's vocabulary has {vocab} tokens"
                ),
            }),
            None => Ok(()),
        }
    }
}

/// An integer count field (`n`, `top_logprobs`, `repeat_last_n`): absent or `null` is `None`,
/// and a whole number is that integer — `1.0` reads as `1`, as OpenAI's own validation reads it.
/// Anything else is a 400 naming `param`, where typing the field as an integer made it a
/// body-parse failure that named nothing.
fn whole_number(
    param: &'static str,
    v: Option<&serde_json::Value>,
) -> Result<Option<i64>, ParamError> {
    let Some(v) = v.filter(|v| !v.is_null()) else {
        return Ok(None);
    };
    if let Some(i) = v.as_i64() {
        return Ok(Some(i));
    }
    if let Some(u) = v.as_u64() {
        // Past `i64`: still a count, and every caller rejects one this large.
        return Ok(Some(i64::try_from(u).unwrap_or(i64::MAX)));
    }
    match v.as_f64() {
        Some(f) if f.fract() == 0.0 && (i64::MIN as f64..=i64::MAX as f64).contains(&f) => {
            Ok(Some(f as i64))
        }
        _ => Err(ParamError {
            param,
            message: format!("{param} must be an integer, got {v}"),
        }),
    }
}

/// OpenAI's bound on a `logit_bias` value, either sign.
const LOGIT_BIAS_LIMIT: f64 = 100.0;

/// OpenAI `logit_bias` (`{"<token id>": bias}`) as `(id, bias)` pairs sorted by id. Absent or
/// `null` is no bias.
///
/// A key must be the id in canonical decimal (`"5"`, never `"+5"` or `"05"`), and an id may
/// appear once: otherwise several spellings of one token would stack their biases past the
/// validated range.
fn parse_logit_bias(v: Option<&LogitBiasArg>) -> Result<Vec<(u32, f32)>, ParamError> {
    let err = |message: String| ParamError {
        param: "logit_bias",
        message,
    };
    let entries = match v {
        None => return Ok(Vec::new()),
        Some(LogitBiasArg::Entries(e)) => e,
        Some(LogitBiasArg::NotAnObject(t)) => {
            return Err(err(format!(
                "logit_bias must be an object mapping token ids to biases, got a {t}"
            )))
        }
    };
    let mut out = Vec::with_capacity(entries.len());
    for (key, val) in entries {
        let canonical = key.bytes().all(|b| b.is_ascii_digit())
            && (key == "0" || (!key.is_empty() && !key.starts_with('0')));
        let id: u32 = canonical
            .then(|| key.parse().ok())
            .flatten()
            .ok_or_else(|| {
                err(format!(
                    "logit_bias key {key:?} is not a token id (a non-negative integer written \
                     without sign or leading zeros)"
                ))
            })?;
        let bias = val
            .as_f64()
            .ok_or_else(|| err(format!("logit_bias for token {id} must be a number")))?;
        if !(-LOGIT_BIAS_LIMIT..=LOGIT_BIAS_LIMIT).contains(&bias) {
            return Err(err(format!(
                "logit_bias for token {id} must be between -{LOGIT_BIAS_LIMIT} and \
                 {LOGIT_BIAS_LIMIT}, got {bias}"
            )));
        }
        out.push((id, bias as f32));
    }
    out.sort_by_key(|&(id, _)| id);
    if let Some(w) = out.windows(2).find(|w| w[0].0 == w[1].0) {
        return Err(err(format!("logit_bias names token {} twice", w[0].0)));
    }
    Ok(out)
}

// ---------------------------------------------------------------------------
// Stop sequences
// ---------------------------------------------------------------------------

/// Incremental stop-sequence matcher over the DECODED text stream.
///
/// The hard part is that a stop string need not align with token boundaries: `"\n\n"` may arrive as
/// `"\n"` + `"\n"`, and `"END"` as `"E"` + `"ND"`. Two rules make that work:
///
/// 1. **Match on the accumulated tail**, not on the individual piece — so a split stop still fires.
/// 2. **Hold back** the longest suffix of the emitted text that is a PREFIX of some stop string.
///    Streaming clients must never see `"E"` from a token that turns out to begin `"END"`; if the
///    next piece completes the stop, that `"E"` was never ours to send. The hold-back is bounded by
///    `longest_stop - 1` bytes, so at most 3-4 bytes of latency in practice.
///
/// On a hit, the text BEFORE the stop string is emitted and the stop string itself is discarded
/// (OpenAI does not include it in the completion).
#[derive(Debug, Default)]
pub struct StopMatcher {
    stops: Vec<String>,
    /// Text seen but not yet emitted (a possible stop prefix).
    held: String,
    hit: bool,
}

impl StopMatcher {
    pub fn new(stops: Vec<String>) -> Self {
        Self {
            stops: stops.into_iter().filter(|s| !s.is_empty()).collect(),
            held: String::new(),
            hit: false,
        }
    }

    pub fn is_active(&self) -> bool {
        !self.stops.is_empty()
    }

    /// A stop sequence has fired: generation must halt and no further text may be emitted.
    pub fn hit(&self) -> bool {
        self.hit
    }

    /// Feed one decoded piece; returns the text that is now SAFE to emit (possibly empty).
    pub fn push(&mut self, piece: &str) -> String {
        if self.hit {
            return String::new();
        }
        if self.stops.is_empty() {
            return piece.to_string();
        }
        self.held.push_str(piece);

        // 1. Full match anywhere in the held tail -> emit the head, drop the stop and the rest.
        if let Some(cut) = self
            .stops
            .iter()
            .filter_map(|s| self.held.find(s.as_str()))
            .min()
        {
            self.hit = true;
            let out = self.held[..cut].to_string();
            self.held.clear();
            return out;
        }

        // 2. No match: hold back the longest suffix that could still BECOME one.
        let hold = self.longest_partial_suffix();
        let split = self.held.len() - hold;
        let out = self.held[..split].to_string();
        self.held.drain(..split);
        out
    }

    /// End of generation with no stop hit: whatever is still held was never a stop, so emit it.
    pub fn flush(&mut self) -> String {
        if self.hit {
            return String::new();
        }
        std::mem::take(&mut self.held)
    }

    /// Length (bytes) of the longest suffix of `held` that is a proper prefix of some stop string.
    /// Always lands on a char boundary: a suffix of `held` equal to `stop[..n]` starts at `stop`'s
    /// first byte, which is a UTF-8 lead byte.
    fn longest_partial_suffix(&self) -> usize {
        let max = self
            .stops
            .iter()
            .map(|s| s.len())
            .max()
            .unwrap_or(0)
            .saturating_sub(1)
            .min(self.held.len());
        for n in (1..=max).rev() {
            let start = self.held.len() - n;
            if !self.held.is_char_boundary(start) {
                continue;
            }
            let tail = &self.held[start..];
            if self
                .stops
                .iter()
                .any(|s| s.as_bytes().starts_with(tail.as_bytes()))
            {
                return n;
            }
        }
        0
    }
}

/// Normalise OpenAI `tool_choice` to a string the generator understands: `"auto"`/`"required"`/
/// `"none"` pass through; a `{"type":"function","function":{"name":N}}` object becomes `N`.
///
/// The caller has already handled ABSENT/`null` (that is "no choice" → `Ok(None)` at the call site).
/// This function is only reached for a PRESENT value, so an object that lacks a usable
/// `function.name` — or any non-string/non-object shape — is a MALFORMED forced-tool request and is
/// a 400 ([`ParamError`]), NOT a silent downgrade to "auto" (audit finding 6).
fn tool_choice_str(v: &serde_json::Value) -> Result<Option<String>, ParamError> {
    match v {
        serde_json::Value::String(s) => Ok(Some(s.clone())),
        serde_json::Value::Object(_) => v
            .get("function")
            .and_then(|f| f.get("name"))
            .and_then(|n| n.as_str())
            .filter(|s| !s.is_empty())
            .map(|s| Some(s.to_owned()))
            .ok_or_else(|| ParamError {
                param: "tool_choice",
                message: "tool_choice object must have a non-empty string `function.name`".into(),
            }),
        _ => Err(ParamError {
            param: "tool_choice",
            message: "tool_choice must be \"auto\"/\"required\"/\"none\" or a function object"
                .into(),
        }),
    }
}

/// The three `tool_choice` values that are POLICIES rather than tool names.
const TOOL_CHOICE_POLICIES: [&str; 3] = ["auto", "none", "required"];

/// The request's `tools`, if any, are an array of function tools each with a string
/// `function.name` — the one field every use of a tool reads. A malformed tool is the request's
/// fault, refused here as a `400` naming `tools` rather than failing a grammar build later.
fn validate_tools(tools: Option<&serde_json::Value>) -> Result<(), ParamError> {
    let bad = |message: String| ParamError {
        param: "tools",
        message,
    };
    let tools = match tools {
        None | Some(serde_json::Value::Null) => return Ok(()),
        Some(serde_json::Value::Array(a)) => a,
        Some(_) => return Err(bad("tools must be an array".into())),
    };
    for (i, t) in tools.iter().enumerate() {
        if t.get("function")
            .and_then(|f| f.get("name"))
            .and_then(serde_json::Value::as_str)
            .filter(|s| !s.is_empty())
            .is_none()
        {
            return Err(bad(format!(
                "tools[{i}] has no non-empty string `function.name`"
            )));
        }
    }
    Ok(())
}

/// Cross-check a normalised `tool_choice` against the request's `tools`, which
/// [`tool_choice_str`] cannot do on its own — it never sees `tools`.
///
/// Two holes this closes, both of which used to produce ordinary unconstrained assistant text
/// (backlog B22). `OaiRenderer::tool_constraint` returns `Ok(None)` the moment `tools` is absent,
/// without ever looking at `tool_choice`, and `run_chat` reads that `None` as "no constraint
/// wanted":
///
/// - **A forced choice with no `tools`.** `"tool_choice":"required"` and no tools is a request the
///   server cannot honour — there is nothing to call — so it is a 400 rather than a silent
///   downgrade to free text. `"none"` is exempt: it asks for no tool call, which is satisfiable
///   with no tools, and `"auto"` means "your discretion".
/// - **A name that is not in `tools`.** A misspelled function name reached the generator as a
///   forced choice and then vanished. With `tools` present it is worse than nothing: the name
///   filter behind `OaiRenderer::tool_constraint` yields an empty array and
///   `forced_tool_call_grammar` builds `{"anyOf": []}`, a grammar that matches no output at all.
///
/// Same policy as the existing malformed-object 400s: a forced tool call the server cannot deliver
/// is an error, never a quiet fallback to "auto" (audit finding 6).
fn validate_tool_choice(
    tool_choice: Option<&str>,
    tools: Option<&serde_json::Value>,
) -> Result<(), ParamError> {
    let Some(choice) = tool_choice else {
        return Ok(());
    };
    if TOOL_CHOICE_POLICIES.contains(&choice) && choice != "required" {
        return Ok(());
    }
    // `tools` may be absent, `null`, or an empty array — all "no tools offered".
    let names: Vec<&str> = tools
        .and_then(|t| t.as_array())
        .map(|a| {
            a.iter()
                .filter_map(|t| t.get("function")?.get("name")?.as_str())
                .collect()
        })
        .unwrap_or_default();
    if names.is_empty() {
        return Err(ParamError {
            param: "tool_choice",
            message: format!(
                "tool_choice {choice:?} requires a non-empty `tools` array; none was supplied"
            ),
        });
    }
    if choice == "required" || names.contains(&choice) {
        return Ok(());
    }
    Err(ParamError {
        param: "tool_choice",
        message: format!(
            "tool_choice {choice:?} names no tool in `tools` (have: {})",
            names.join(", ")
        ),
    })
}

/// A single chat message.  `content` may be a JSON string or a content-part array.
#[derive(Debug, Deserialize, Serialize)]
pub struct ChatMessageDto {
    pub role: String,
    #[serde(default)]
    pub content: Option<serde_json::Value>,
    /// Assistant's prior tool calls (OpenAI `[{id,type,function:{name,arguments}}]`), replayed on the
    /// next turn so the model sees its own calls.
    #[serde(default)]
    pub tool_calls: Option<serde_json::Value>,
    #[serde(default)]
    pub tool_call_id: Option<String>,
    #[serde(default)]
    pub name: Option<String>,
}

// ---------------------------------------------------------------------------
// Response DTOs — /v1/models
// ---------------------------------------------------------------------------

#[derive(Debug, Serialize)]
pub struct ModelsResponse {
    pub object: &'static str,
    pub data: Vec<ModelCard>,
}

#[derive(Debug, Serialize)]
pub struct ModelCard {
    pub id: String,
    pub object: &'static str,
    pub owned_by: &'static str,
}

// ---------------------------------------------------------------------------
// Response DTOs — /v1/chat/completions  (non-streaming)
// ---------------------------------------------------------------------------

#[derive(Debug, Serialize)]
pub struct ChatCompletionResponse {
    pub id: String,
    pub object: &'static str,
    pub created: i64,
    pub model: String,
    pub choices: Vec<CompletionChoice>,
    pub usage: UsageInfo,
}

#[derive(Debug, Serialize)]
pub struct CompletionChoice {
    pub index: u32,
    pub message: AssistantMessage,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub logprobs: Option<ChatLogprobs>,
    pub finish_reason: String,
}

#[derive(Debug, Serialize)]
pub struct AssistantMessage {
    pub role: &'static str,
    pub content: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub reasoning_content: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub tool_calls: Option<Vec<OAIToolCall>>,
}

/// OpenAI-shaped tool call (used in both streaming and non-streaming responses).
#[derive(Debug, Clone, Serialize)]
pub struct OAIToolCall {
    pub index: usize,
    pub id: String,
    #[serde(rename = "type")]
    pub kind: &'static str,
    pub function: OAIFunction,
}

#[derive(Debug, Clone, Serialize)]
pub struct OAIFunction {
    pub name: String,
    pub arguments: String,
}

#[derive(Debug, Serialize)]
pub struct UsageInfo {
    pub prompt_tokens: u32,
    pub completion_tokens: u32,
    pub total_tokens: u32,
    pub prompt_tokens_details: PromptTokensDetails,
}

#[derive(Debug, Serialize)]
pub struct PromptTokensDetails {
    pub cached_tokens: u32,
}

impl UsageInfo {
    /// The `usage` block for one finished generation — shared by the non-streaming body and the
    /// streamed `include_usage` chunk, so the two cannot report different numbers.
    pub fn from_outcome(outcome: &ChatOutcome) -> Self {
        Self {
            prompt_tokens: outcome.prompt_tokens,
            completion_tokens: outcome.completion_tokens,
            total_tokens: outcome
                .prompt_tokens
                .saturating_add(outcome.completion_tokens),
            prompt_tokens_details: PromptTokensDetails {
                cached_tokens: outcome.cached_tokens,
            },
        }
    }
}

// ---------------------------------------------------------------------------
// Response DTOs — /v1/chat/completions  (streaming chunks)
// ---------------------------------------------------------------------------

#[derive(Debug, Serialize)]
pub struct ChatCompletionChunk {
    pub id: String,
    pub object: &'static str,
    pub created: i64,
    pub model: String,
    pub choices: Vec<ChunkChoice>,
    /// Only on the final `stream_options.include_usage` chunk.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub usage: Option<UsageInfo>,
}

#[derive(Debug, Serialize)]
pub struct ChunkChoice {
    pub index: u32,
    pub delta: DeltaPayload,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub logprobs: Option<ChatLogprobs>,
    pub finish_reason: Option<String>,
}

/// The `delta` field inside a streaming chunk.  Fields absent when `None`.
#[derive(Debug, Default, Serialize)]
pub struct DeltaPayload {
    #[serde(skip_serializing_if = "Option::is_none")]
    pub role: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub content: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub reasoning_content: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub tool_calls: Option<Vec<OAIToolCall>>,
}

// ---------------------------------------------------------------------------
// Observability
// ---------------------------------------------------------------------------

/// Per-request id: a process-monotonic counter, NOT a timestamp.
///
/// It is deliberately not derived from the wall clock. Two requests admitted in the same
/// millisecond (routine under `--parallel N`) would collide on a `now()`-based id, and the whole
/// value of the id is that the arrival line and the completion line for ONE request can be joined
/// in a log that has N of them interleaved. It is also NOT the wire `id` ([`make_id`]): that one is
/// a client-facing `chatcmpl-…` string, and pinning a log key to a wire format is how the log
/// breaks when the wire format moves.
static REQ_SEQ: AtomicU64 = AtomicU64::new(1);

fn next_req_id() -> u64 {
    REQ_SEQ.fetch_add(1, Ordering::Relaxed)
}

/// The server-wide counters behind the periodic throughput line, and the two gauges behind
/// `active`/`queued`.
///
/// **Everything here is an atomic and nothing here is a lock.** The only counter touched from
/// inside a generation is [`Self::bump_gen`], one relaxed `fetch_add` per emitted delta — the
/// decode loop must not acquire anything, because it is holding the GPU baton for every other
/// sequence behind it (the same reason the SSE channel is unbounded).
///
/// The four `interval_*` counters are DRAINED (swapped to zero) by each report, which is what makes
/// the reported numbers cover the interval rather than the process lifetime. The periodic line
/// never reads a cumulative total: a total nobody drains is the thing that silently turns a rate
/// into an average-since-boot. The lifetime counters in [`Self::lifetime`] exist for `/metrics`
/// only, where the scraper takes the rate itself.
#[derive(Debug, Default)]
struct ServeStats {
    /// Prompt tokens PREFILLED in this interval. Folded once per request, at completion — the real
    /// count from [`ChatOutcome`], which is not knowable before the generator has tokenized.
    interval_prompt_tokens: AtomicU64,
    /// Tokens GENERATED in this interval, live. Incremented per delta while a generation runs (so a
    /// long request shows up in the intervals it spans, not only in the one it ends in) and
    /// RECONCILED at completion against `ChatOutcome::completion_tokens`, which is authoritative:
    /// a delta is a text piece and is only approximately a token (a think-tag boundary can split
    /// or merge one). The correction is signed, hence `i64`.
    interval_gen_tokens: AtomicI64,
    /// Requests that COMPLETED in this interval (success or failure).
    interval_completed: AtomicU64,
    /// Requests that FAILED in this interval — a subset of `interval_completed`.
    interval_failed: AtomicU64,
    /// Gauge: requests generating right now (holding a slot permit).
    active: AtomicU64,
    /// Gauge: requests admitted by the handler but still waiting for a slot permit.
    queued: AtomicU64,
    /// Which interval is currently open. Incremented by every [`Self::drain`].
    ///
    /// A completion's correction is only meaningful against the deltas it corrects, and those
    /// deltas may already have been drained and REPORTED. Stamping each request's live count with
    /// the window it landed in is what lets [`Self::fold_completion`] tell "still correctable" from
    /// "already published" (backlog B24).
    window: AtomicU64,
    /// Never-drained counters behind `/metrics`.
    lifetime: metrics::Lifetime,
}

impl ServeStats {
    /// One decoded piece. The ONE call on the hot path — a single relaxed add.
    fn bump_gen(&self, n: i64) {
        self.interval_gen_tokens.fetch_add(n, Ordering::Relaxed);
    }

    /// The interval currently accepting tokens.
    fn window(&self) -> u64 {
        self.window.load(Ordering::Relaxed)
    }

    /// Fold one finished request's exact tallies in, once.
    ///
    /// **The correction is clamped to what this request still has in the OPEN window.** Deltas are
    /// only an estimate of tokens (a think-tag boundary can split or merge one), so completion
    /// reconciles against `ChatOutcome`'s authoritative count. But a retraction cannot reach a
    /// window that has already been drained and logged, and subtracting it from the current one
    /// takes the tokens out of whatever OTHER request is generating now — which is how a −1 from
    /// request A turned request B's three real tokens into two (B24, proved).
    ///
    /// So a negative correction is applied only against `rec.deltas_in_window`, and only while
    /// `rec.window` is still open. Anything older stays as it was reported: an interval line is a
    /// statement about a window that has closed, and the honest move is to leave it alone rather
    /// than to bill the difference to somebody else. A POSITIVE correction is always applied — it
    /// is new information about tokens nobody has counted yet, the same shape as `prompt_tokens`
    /// arriving at completion.
    fn fold_completion(&self, rec: &ReqRecord) {
        self.interval_prompt_tokens
            .fetch_add(u64::from(rec.prompt_tokens), Ordering::Relaxed);
        let correction = i64::from(rec.gen_tokens) - rec.deltas as i64;
        if correction > 0 {
            self.bump_gen(correction);
        } else if correction < 0 && rec.window == self.window() {
            // Retract at most what this request itself put into the window that is still open.
            let retractable = rec.deltas_in_window.min(i64::MAX as u64) as i64;
            self.bump_gen(-correction.abs().min(retractable));
        }
        self.interval_completed.fetch_add(1, Ordering::Relaxed);
        self.lifetime.fold_completion(rec);
    }

    /// Fold one request that ended in an error. Its partial deltas are already counted; there is no
    /// [`ChatOutcome`] to reconcile against, so nothing is corrected.
    fn fold_failure(&self) {
        self.interval_completed.fetch_add(1, Ordering::Relaxed);
        self.interval_failed.fetch_add(1, Ordering::Relaxed);
        self.lifetime.fold_failure();
    }

    /// Take the interval counters (resetting them to zero) and sample the gauges. `elapsed` is the
    /// REAL time since the last drain, not the nominal period — a tick that ran late must not
    /// inflate the rate it reports.
    fn drain(&self, elapsed: Duration) -> StatsWindow {
        // Close the current window BEFORE taking the counters: from here on, a completion whose
        // deltas landed in the old window can no longer retract them (see `fold_completion`).
        self.window.fetch_add(1, Ordering::Relaxed);
        StatsWindow {
            elapsed,
            prompt_tokens: self.interval_prompt_tokens.swap(0, Ordering::Relaxed),
            gen_tokens: self.interval_gen_tokens.swap(0, Ordering::Relaxed).max(0) as u64,
            completed: self.interval_completed.swap(0, Ordering::Relaxed),
            failed: self.interval_failed.swap(0, Ordering::Relaxed),
            active: self.active.load(Ordering::Relaxed),
            queued: self.queued.load(Ordering::Relaxed),
            busy_slots: 0,
            total_slots: 0,
        }
    }
}

/// One interval's drained counters — the whole input to one periodic log line.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
struct StatsWindow {
    elapsed: Duration,
    prompt_tokens: u64,
    gen_tokens: u64,
    completed: u64,
    failed: u64,
    active: u64,
    queued: u64,
    /// Slot permits held across every hosted model — KV slot occupancy.
    busy_slots: u64,
    /// Slot permits in existence across every hosted model (the sum of `--parallel N`).
    total_slots: u64,
}

impl StatsWindow {
    /// Was there anything to report? An interval in which the server did nothing at all emits NO
    /// line — the periodic report is activity-only, deliberately not a heartbeat, so an idle server
    /// leaves a clean log. A request that is mid-generation counts as activity (`active > 0`) even
    /// when it has produced no token yet, so a long single request still reports every interval it
    /// spans.
    fn has_activity(&self) -> bool {
        self.prompt_tokens > 0
            || self.gen_tokens > 0
            || self.completed > 0
            || self.active > 0
            || self.queued > 0
    }

    /// Prompt tokens ingested per WALL second of the interval.
    ///
    /// This is the server's aggregate ingest throughput, NOT one model's prefill speed: the
    /// denominator is the interval, including the time the server spent decoding or idle. The
    /// per-request completion line carries the other number (that request's `prompt_tokens / TTFT`),
    /// and the two are supposed to differ — one answers "how much is this box doing", the other
    /// "how fast is this model".
    fn prefill_tps(&self) -> f64 {
        per_second(self.prompt_tokens, self.elapsed)
    }

    /// Tokens generated per WALL second of the interval — aggregate across every in-flight request.
    /// Same scope note as [`Self::prefill_tps`].
    fn decode_tps(&self) -> f64 {
        per_second(self.gen_tokens, self.elapsed)
    }
}

/// `n` per second over `d`. A zero (or absurdly small) window yields 0.0 rather than an infinity —
/// a log line reading `inf` is worse than one reading 0.
fn per_second(n: u64, d: Duration) -> f64 {
    let secs = d.as_secs_f64();
    if secs > 0.0 {
        n as f64 / secs
    } else {
        0.0
    }
}

/// RAII gauge for [`ServeStats::queued`]: a request waiting for a slot permit. Dropped the moment
/// the permit is acquired (or the acquire ends on shutdown, deadline expiry, or disconnect).
///
/// A guard rather than a matching `fetch_sub` because there are four ways out of the wait — got
/// the permit, the semaphore closed, the request deadline expired, or the task was dropped — and a
/// gauge that leaks on any of them reads as a permanently-queued request forever after.
struct QueuedGuard(Arc<ServeStats>);

impl QueuedGuard {
    fn new(stats: Arc<ServeStats>) -> Self {
        stats.queued.fetch_add(1, Ordering::Relaxed);
        Self(stats)
    }
}

impl Drop for QueuedGuard {
    fn drop(&mut self) {
        self.0.queued.fetch_sub(1, Ordering::Relaxed);
    }
}

/// RAII gauge for [`ServeStats::active`]: a request holding a slot permit and generating. Moved
/// INTO the blocking task alongside the permit, so it is released on exactly the same events the
/// permit is — including an unwinding panic inside the decode closure.
struct ActiveGuard(Arc<ServeStats>);

impl ActiveGuard {
    fn new(stats: Arc<ServeStats>) -> Self {
        stats.active.fetch_add(1, Ordering::Relaxed);
        Self(stats)
    }
}

impl Drop for ActiveGuard {
    fn drop(&mut self) {
        self.0.active.fetch_sub(1, Ordering::Relaxed);
    }
}

/// The per-request tally kept INSIDE the generation, as plain locals in the blocking task. It is
/// folded into [`ServeStats`] once, at completion — the request's own timing needs no sharing, and
/// making it shared would put a second atomic (or worse) on the decode path for nothing.
#[derive(Debug)]
struct ReqTally {
    started: Instant,
    /// When the FIRST delta arrived: the boundary between prefill and decode. `None` means the
    /// generation produced nothing.
    first_delta: Option<Instant>,
    /// Text deltas seen (content + reasoning). Reconciled against the real token count at the end.
    deltas: u64,
    /// The [`ServeStats`] window `deltas_in_window` is counted against.
    window: u64,
    /// Deltas this request has contributed to `window` — i.e. how much of the still-open interval
    /// is this request's, and therefore the most a completion correction may retract from it (B24).
    deltas_in_window: u64,
}

impl ReqTally {
    fn new() -> Self {
        Self {
            started: Instant::now(),
            first_delta: None,
            deltas: 0,
            window: 0,
            deltas_in_window: 0,
        }
    }

    /// Called from the generator's `on_delta` callback for a TEXT delta. A few increments, one
    /// relaxed atomic load and one relaxed atomic add — no lock, no allocation, nothing that can
    /// block the decode loop.
    ///
    /// The load is what keeps `deltas_in_window` honest across a drain: a reporter tick between two
    /// deltas moves the window, and this request's share of the new one restarts at zero. The load
    /// and the add are not atomic together, so a drain landing exactly between them can misplace a
    /// single token; that is one token on an interval line, and closing it would mean a lock on the
    /// decode path, which is the one thing this whole structure exists to avoid.
    fn on_text_delta(&mut self, stats: &ServeStats) {
        if self.first_delta.is_none() {
            self.first_delta = Some(Instant::now());
        }
        let w = stats.window();
        if w != self.window {
            self.window = w;
            self.deltas_in_window = 0;
        }
        self.deltas += 1;
        self.deltas_in_window += 1;
        stats.bump_gen(1);
    }

    /// Close the tally out against the generator's authoritative counts.
    fn finish(&self, outcome: ChatOutcome, finish: Finish) -> ReqRecord {
        let total = self.started.elapsed();
        // TTFT is the prefill boundary. With no delta at all (an empty completion) there is no
        // boundary to draw, so the whole request counts as prefill and decode time is zero.
        let prefill = self
            .first_delta
            .map_or(total, |t| t.saturating_duration_since(self.started));
        ReqRecord {
            // The tokens this request actually PREFILLED: what its prefill time was spent on, and
            // what the throughput counters have always summed. A cached prefix cost nothing.
            prompt_tokens: outcome.prompt_tokens.saturating_sub(outcome.cached_tokens),
            gen_tokens: outcome.completion_tokens,
            deltas: self.deltas,
            window: self.window,
            deltas_in_window: self.deltas_in_window,
            prefill,
            decode: total.saturating_sub(prefill),
            total,
            finish,
        }
    }
}

/// One finished request, as the completion log line and [`ServeStats::fold_completion`] see it.
#[derive(Debug, Clone, Copy)]
struct ReqRecord {
    prompt_tokens: u32,
    gen_tokens: u32,
    deltas: u64,
    /// The stats window this request's last deltas landed in — see [`ServeStats::fold_completion`].
    window: u64,
    /// How many of `deltas` were counted into `window`.
    deltas_in_window: u64,
    /// Time to the first delta — the prefill.
    prefill: Duration,
    /// From the first delta to the end — the decode.
    decode: Duration,
    total: Duration,
    finish: Finish,
}

impl ReqRecord {
    /// THIS request's prefill speed: prompt tokens over its time-to-first-delta. A per-request
    /// number, unlike [`StatsWindow::prefill_tps`].
    fn prefill_tps(&self) -> f64 {
        per_second(u64::from(self.prompt_tokens), self.prefill)
    }

    /// THIS request's decode speed: generated tokens over the time after the first delta.
    fn decode_tps(&self) -> f64 {
        per_second(u64::from(self.gen_tokens), self.decode)
    }
}

/// Emit one request's completion line at INFO. The counterpart to the arrival line
/// ([`log_request_start`]), joined to it by `req`.
fn log_request_done(req_id: u64, model: &str, stream: bool, rec: &ReqRecord) {
    tracing::info!(
        req = req_id,
        model,
        stream,
        prompt_tokens = rec.prompt_tokens,
        gen_tokens = rec.gen_tokens,
        prefill_tps = format_args!("{:.1}", rec.prefill_tps()),
        decode_tps = format_args!("{:.1}", rec.decode_tps()),
        total_ms = format_args!("{:.0}", rec.total.as_secs_f64() * 1000.0),
        finish = rec.finish.as_str(),
        "request done"
    );
}

/// One request's arrival, as its start line reports it.
struct RequestStart<'a> {
    /// The route that generates; two exist and the log line names which.
    route: &'a str,
    model: &'a str,
    messages: usize,
    prompt_chars: usize,
    prompt_tokens: Option<u32>,
    max_tokens: Option<u32>,
    stream: bool,
}

/// Emit one request's arrival line at INFO.
///
/// `prompt_tokens` is the rendered prompt's real count from [`ChatGenerator::prepare`], and
/// absent for a generator that cannot count before generating — `prompt_chars`, the size of the
/// messages, is the proxy that is always there. The completion line carries the count
/// [`ChatOutcome`] reports either way.
///
/// **No prompt text, ever.** Counts only. Putting user prompt text into an operator's logs is a
/// privacy decision that has been made in the negative — do not add a preview here, not even
/// truncated, not even behind a flag.
fn log_request_start(req_id: u64, start: RequestStart<'_>) {
    let RequestStart {
        route,
        model,
        messages,
        prompt_chars,
        prompt_tokens,
        max_tokens,
        stream,
    } = start;
    tracing::info!(
        req = req_id,
        route,
        model,
        messages,
        prompt_chars,
        // Left off the line, rather than printed as a placeholder, when the generator cannot count.
        prompt_tokens,
        max_tokens = ?max_tokens,
        stream,
        "request start"
    );
}

/// The configured period for the periodic throughput line, or `None` when it is switched OFF.
///
/// `serve.stats_interval_secs` (`INFR_SERVE_STATS_SECS`), where `0` means "no periodic line" —
/// the same "0 disables" grammar as [`request_timeout`], and for the same reason: an operator
/// piping this server's logs somewhere expensive needs a way to say no from the environment, over
/// a config file that said yes.
fn stats_interval(cfg: &Config) -> Option<Duration> {
    let secs = cfg.serve.stats_interval_secs;
    (secs > 0).then(|| Duration::from_secs(secs))
}

/// The periodic throughput reporter: drain the interval counters every `period` and, IF anything
/// happened, log one line.
///
/// **Shutdown.** It polls the same process-wide latch [`shutdown_latched`] does, at the same 50 ms
/// granularity, so a Ctrl-C ends it at the next poll rather than up to a full period later — and it
/// is a plain tokio task, which cannot hold the process open by itself: when `serve_state` returns
/// the runtime drops and the task goes with it. It emits one FINAL drain on the way out so the
/// tokens generated in the last partial interval are not silently dropped.
async fn stats_reporter(state: AppState, period: Duration) {
    const POLL: Duration = Duration::from_millis(50);
    let mut last = Instant::now();
    loop {
        tokio::time::sleep(POLL).await;
        let shutting_down = infr_core::shutdown::shutdown_requested();
        if !shutting_down && last.elapsed() < period {
            continue;
        }
        let mut window = state.stats.drain(last.elapsed());
        (window.busy_slots, window.total_slots) = state.slot_occupancy();
        last = Instant::now();
        if window.has_activity() {
            tracing::info!(
                interval_s = format_args!("{:.1}", window.elapsed.as_secs_f64()),
                prefill_tps = format_args!("{:.1}", window.prefill_tps()),
                decode_tps = format_args!("{:.1}", window.decode_tps()),
                gen_tokens = window.gen_tokens,
                prompt_tokens = window.prompt_tokens,
                completed = window.completed,
                failed = window.failed,
                active = window.active,
                queued = window.queued,
                kv_slots = format_args!("{}/{}", window.busy_slots, window.total_slots),
                "serve stats"
            );
        }
        if shutting_down {
            return;
        }
    }
}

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
    /// `serve.max_tokens_cap` off it instead of the environment; it is an EXPLICIT constructor
    /// parameter on every entry point that can host a real model, so an embedder cannot silently
    /// end up with auth disabled by forgetting to pass one.
    cfg: Arc<Config>,
    /// Server-wide request/throughput counters (B10). Shared with the periodic reporter task
    /// [`stats_reporter`] that `serve_state` spawns; a state built for tests simply has no reporter
    /// draining it.
    stats: Arc<ServeStats>,
    /// When this state was built, for `/status`'s uptime.
    started: Instant,
    /// The listening socket a request arrived on, which the `Host` check (`host::host_gate`)
    /// reads. `None` for a router served some other way, which is then checked only when
    /// `serve.allowed_hosts` is set.
    bind: Option<host::Bind>,
    /// In-flight request accounting for `serve.idle_timeout_secs`: a request enters before the
    /// router runs and leaves when its response body ends, so idle exit can tell a quiet server
    /// from one still streaming an answer.
    activity: Arc<idle::Activity>,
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
            activity: Arc::default(),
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
            activity: Arc::default(),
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
            activity: Arc::default(),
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
        // The activity extension must be layered OUTSIDE `idle::track` (last added = outermost),
        // or the middleware runs before the extension it extracts and every request is a 500.
        .layer(middleware::from_fn(idle::track))
        .layer(Extension(state.activity.clone()))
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
    // Serve an inherited systemd listener (TCP or Unix) when there is one, else bind `addr`.
    // The bound address, not the requested one, is what the `Host` check reads: with port 0 only
    // the listener knows the port a client will name.
    match infr_plat::socket::activated_listener()? {
        Some(ActivatedListener::Tcp(listener)) => {
            let listener = tokio::net::TcpListener::from_std(listener)?;
            let addr = listener.local_addr()?;
            tracing::info!(%addr, "using systemd TCP socket");
            state.bind = Some(host::Bind::Tcp(addr));
            serve_listener(state, listener).await
        }
        #[cfg(unix)]
        Some(ActivatedListener::Unix(listener)) => {
            let listener = tokio::net::UnixListener::from_std(listener)?;
            tracing::info!(addr = ?listener.local_addr()?, "using systemd Unix socket");
            state.bind = Some(host::Bind::Unix);
            serve_listener(state, listener).await
        }
        None => {
            let listener = tokio::net::TcpListener::bind(addr).await?;
            state.bind = Some(host::Bind::Tcp(listener.local_addr()?));
            serve_listener(state, listener).await
        }
    }
}

/// The listener-independent half of [`serve_state`]: the reporter task, the router and the
/// graceful-shutdown wiring, over any [`axum::serve::Listener`] (TCP or Unix).
async fn serve_listener<L>(state: AppState, listener: L) -> anyhow::Result<()>
where
    L: axum::serve::Listener,
    L::Addr: std::fmt::Debug,
{
    let addr = listener.local_addr()?;
    let n_models = state.models.len();
    let activity = state.activity.clone();
    let idle_secs = state.cfg.serve.idle_timeout_secs;
    // Serving starts NOW; the idle clock must not run while the model was still loading.
    activity.start_serving();
    // The periodic throughput reporter (B10), unless `serve.stats_interval_secs` is 0. It reads the
    // SAME shutdown latch the drain path does, and it is aborted here as well: whichever way the
    // server ends, no task is left ticking.
    let reporter = stats_interval(&state.cfg)
        .map(|period| tokio::spawn(stats_reporter(state.clone(), period)));
    let router = build_router(state);
    tracing::info!(?addr, %n_models, %idle_secs, "infr-server listening");
    let served = axum::serve(listener, router)
        .with_graceful_shutdown(server_shutdown(activity, idle_secs))
        .await;
    if let Some(h) = reporter {
        h.abort();
    }
    served?;
    Ok(())
}

/// Stop accepting when either the process-wide latch is set or the server has been idle for
/// `idle_secs` (when that is non-zero). Idle shutdown closes admission, lets in-flight requests
/// finish — [`idle::track`] holds a lease for each — and returns a clean exit so a socket
/// supervisor can start the process again on the next connection.
async fn server_shutdown(activity: Arc<idle::Activity>, idle_secs: u64) {
    if idle_secs == 0 {
        shutdown_latched().await;
    } else {
        tokio::select! {
            _ = shutdown_latched() => {}
            _ = activity.wait_idle(Duration::from_secs(idle_secs)) => {
                tracing::info!(idle_secs, "idle timeout reached — shutting down");
            }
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

/// Bearer auth for this route is [`require_auth`], layered in front of it by [`build_router`].
async fn chat_completions_handler(
    State(state): State<AppState>,
    Extension(activity): Extension<idle::Guard>,
    headers: HeaderMap,
    body: Result<Json<ChatRequest>, JsonRejection>,
) -> Response {
    let Json(req) = match body {
        Ok(j) => j,
        Err(e) => return body_rejection(e),
    };
    let mut params = match GenParams::from_request(&req) {
        Ok(p) => p,
        Err(e) => return param_error(Some(e.param), e.message),
    };
    // Cap an absurd explicit budget so one request can't pin a slot forever. Unset stays unset.
    params.max_tokens = clamp_max_tokens(params.max_tokens, max_tokens_cap(&state.cfg));
    params.tenant = request_tenant(&state.cfg, &headers);
    if req.messages.is_empty() {
        return param_error(
            Some(CHAT_INPUT),
            "messages must contain at least one message".into(),
        );
    }
    let messages: Vec<ChatMessage> = match req.messages.iter().map(dto_to_engine).collect() {
        Ok(m) => m,
        Err(e) => return param_error(Some(e.param), e.message),
    };
    // Pass the request's `tools` array THROUGH as a Value (moved into the blocking task) — no
    // Value→string→Value round-trip (audit finding 6).
    let tools: Option<serde_json::Value> = req.tools.clone();
    // A PRESENT-but-malformed forced tool_choice is a 400, not a silent downgrade to "auto".
    let tool_choice: Option<String> = match req.tool_choice.as_ref() {
        None | Some(serde_json::Value::Null) => None,
        Some(v) => match tool_choice_str(v) {
            Ok(tc) => tc,
            Err(e) => return param_error(Some(e.param), e.message),
        },
    };
    // …and a WELL-FORMED forced choice the server cannot honour is a 400 too: the constraint
    // builder ignores `tool_choice` entirely when `tools` is absent, so without this the request
    // would quietly generate ordinary text instead (B22).
    if let Err(e) = validate_tools(tools.as_ref())
        .and_then(|()| validate_tool_choice(tool_choice.as_deref(), tools.as_ref()))
    {
        return param_error(Some(e.param), e.message);
    }

    // Route to the hosted model named in the request (exact id), else the default (first) entry.
    // The response `model` field echoes the entry ACTUALLY served, not the raw request string, so a
    // client that omitted/mis-named the model sees which one answered.
    let entry = state.route(&req.model);
    if params.logprobs {
        if let Some(engine) = &entry.engine {
            if !engine.supports_logprobs() {
                return param_error(
                    Some("logprobs"),
                    "logprobs: returning log probabilities is not supported by this backend".into(),
                );
            }
        }
    }
    // `logit_bias` ids depend on the model, so they are checked only once it is known, and only
    // when there are any. No engine (a headless state) answers 500 further on, whatever the ids.
    if let (false, Some(engine)) = (params.logit_bias.is_empty(), &entry.engine) {
        if let Err(e) = params.check_vocab(engine.vocab_size()) {
            return param_error(Some(e.param), e.message);
        }
    }
    let model_id = entry.id.to_string();
    let ctx = ReqCtx {
        id: next_req_id(),
        cid: make_id(),
        model_id,
        created: unix_ts(),
        // Resolved and armed HERE, once, so preparation, slot queueing and generation share one
        // wall-clock budget and nothing reaches for the config from inside a blocking task.
        // `None` (the default) = no deadline, exactly as before.
        deadline: request_timeout(&state.cfg).and_then(RequestDeadline::arm),
        keep_alive: sse_keep_alive(&state.cfg),
        stream: req.stream,
        include_usage: req.stream_options.as_ref().is_some_and(|o| o.include_usage),
        stats: state.stats.clone(),
        activity,
    };
    let prompt_chars = messages.iter().map(|m| m.content.len()).sum();
    let n_messages = messages.len();

    // Prepare the request before queueing for a slot and before a stream's `200`: the arrival
    // line gets the real prompt count, and an over-long or unservable request is refused here
    // instead of after it waited for a slot (or, streamed, as an error frame after a `200`).
    let (messages, tools, tool_choice, params, prepared) = match entry.engine.clone() {
        None => (messages, tools, tool_choice, params, Ok(None)),
        Some(engine) => {
            let joined = prepare_bounded(&entry, &ctx, move || {
                let prepared =
                    engine.prepare(&messages, tools.as_ref(), tool_choice.as_deref(), &params);
                (messages, tools, tool_choice, params, prepared)
            })
            .await;
            match joined {
                Ok(parts) => parts,
                Err(resp) => return *resp,
            }
        }
    };
    let prompt_tokens = prepared
        .as_ref()
        .ok()
        .and_then(|p| p.as_ref().map(|p| p.prompt_tokens));
    let (prepared, refused) = match prepared {
        Err(e) => (None, Some(e)),
        Ok(Some(PreparedRequest {
            prompt_tokens,
            context_length: Some(max),
            ..
        })) if prompt_tokens > max => (
            None,
            Some(
                ContextLengthExceeded::prompt_too_long(
                    CHAT_INPUT,
                    max as usize,
                    prompt_tokens as usize,
                )
                .into(),
            ),
        ),
        Ok(p) => (p, None),
    };
    log_request_start(
        ctx.id,
        RequestStart {
            route: "/v1/chat/completions",
            model: &ctx.model_id,
            messages: n_messages,
            prompt_chars,
            prompt_tokens,
            max_tokens: params.max_tokens,
            stream: ctx.stream,
        },
    );
    if let Some(e) = refused {
        ctx.stats.fold_failure();
        tracing::warn!(req = ctx.id, error = %e, "request refused before generation");
        return error_response(&e, CHAT_INPUT);
    }

    if ctx.stream {
        streaming(entry, prepared, messages, tools, tool_choice, params, ctx).await
    } else {
        non_streaming(entry, prepared, messages, tools, tool_choice, params, ctx).await
    }
}

/// An armed wall-clock deadline for one request: when it expires and the configured duration (kept
/// for log lines). Armed at request admission so preparation, slot queueing and generation share
/// one budget.
#[derive(Clone, Copy)]
struct RequestDeadline {
    at: tokio::time::Instant,
    total: Duration,
}

impl RequestDeadline {
    fn arm(total: Duration) -> Option<Self> {
        tokio::time::Instant::now()
            .checked_add(total)
            .map(|at| Self { at, total })
    }

    fn expired(self) -> bool {
        tokio::time::Instant::now() >= self.at
    }
}

/// Everything about one in-flight request that is not its messages: identity (the log's `req` and
/// the wire's `chatcmpl-…`), the reply framing, the deadline policy, and the shared counters.
///
/// It exists because [`streaming`] and [`non_streaming`] took nine positional arguments and the
/// instrumentation wanted three more — at which point the next `String` inserted in the wrong slot
/// is a bug the compiler cannot see.
#[derive(Clone)]
struct ReqCtx {
    /// Log-only, monotonic. See [`next_req_id`].
    id: u64,
    /// The client-facing completion id (`chatcmpl-…`).
    cid: String,
    /// The model that ACTUALLY answered, echoed on the wire.
    model_id: String,
    created: i64,
    deadline: Option<RequestDeadline>,
    /// How long a stream may go quiet before a keep-alive comment; `None` sends none.
    keep_alive: Option<Duration>,
    stream: bool,
    /// `stream_options.include_usage`: end the stream with a `usage` chunk.
    include_usage: bool,
    stats: Arc<ServeStats>,
    /// Held for the request's whole life, including each generation task's blocking thread — a
    /// client that disconnects does not make work that is still running "idle".
    activity: idle::Guard,
}

// ---------------------------------------------------------------------------
// Admission and the generation runners both routes share
// ---------------------------------------------------------------------------

/// The request field a chat request's prompt comes from, which an over-long prompt's `400` names.
const CHAT_INPUT: &str = "messages";

/// Run `f` — a request's preparation: template render, tokenization, prompt count — on a blocking
/// thread, admitted by the model's preparation bound ([`ModelEntry::prepares`]). Every route that
/// readies a request before it queues goes through here, so they share one bound. A failure is
/// already the response, counted and logged.
async fn prepare_bounded<T: Send + 'static>(
    entry: &ModelEntry,
    ctx: &ReqCtx,
    f: impl FnOnce() -> T + Send + 'static,
) -> Result<T, Box<Response>> {
    // A client that hangs up while waiting here drops this future, and its place in the queue
    // with it; the permit is held for exactly the preparation.
    let acquired = match ctx.deadline {
        None => entry.prepares.clone().acquire_owned().await,
        Some(dl) => {
            if dl.expired() {
                return Err(queue_timeout(ctx, dl, "waiting to prepare"));
            }
            match tokio::time::timeout_at(dl.at, entry.prepares.clone().acquire_owned()).await {
                Ok(acquired) => acquired,
                Err(_elapsed) => return Err(queue_timeout(ctx, dl, "waiting to prepare")),
            }
        }
    };
    let Ok(permit) = acquired else {
        ctx.stats.fold_failure();
        return Err(Box::new(json_error(
            StatusCode::SERVICE_UNAVAILABLE,
            "server shutting down".into(),
        )));
    };
    tokio::task::spawn_blocking(move || {
        let _permit = permit;
        f()
    })
    .await
    .map_err(|e| {
        ctx.stats.fold_failure();
        tracing::warn!(req = ctx.id, error = %e, "request preparation failed");
        Box::new(json_error(StatusCode::INTERNAL_SERVER_ERROR, e.to_string()))
    })
}

/// A generation slot held on one model: its permit and the `active` gauge, released together.
///
/// MOVED into the blocking task and dropped when it ends: a slot is held for exactly the
/// generation, the next queued request is admitted the moment it frees, and the gauge — released
/// on the same events, an unwinding panic included — can never disagree with it.
struct Slot {
    _permit: tokio::sync::OwnedSemaphorePermit,
    _active: ActiveGuard,
}

/// Record and answer a request whose wall-clock deadline expired while queued before generation.
fn queue_timeout(ctx: &ReqCtx, dl: RequestDeadline, stage: &str) -> Box<Response> {
    ctx.stats.fold_failure();
    tracing::warn!(
        req = ctx.id,
        timeout_s = dl.total.as_secs(),
        "request deadline hit while {stage}"
    );
    Box::new(json_error(
        StatusCode::GATEWAY_TIMEOUT,
        format!("request deadline exceeded while {stage}"),
    ))
}

/// Wait for a free slot ON THIS MODEL. With `--parallel N`, the (N+1)'th concurrent request to
/// this model queues HERE — in the async runtime, holding no thread — and is admitted FIFO as soon
/// as one of that model's generations finishes. A different model's slots are independent. The
/// guard is what the periodic line's `queued` counts; it drops however the wait ends.
async fn acquire_slot(entry: &ModelEntry, ctx: &ReqCtx) -> Result<Slot, Box<Response>> {
    let stats = &ctx.stats;
    let queued = QueuedGuard::new(stats.clone());
    let acquired = match ctx.deadline {
        None => entry.slots.clone().acquire_owned().await,
        Some(dl) => {
            if dl.expired() {
                return Err(queue_timeout(ctx, dl, "waiting for a slot"));
            }
            match tokio::time::timeout_at(dl.at, entry.slots.clone().acquire_owned()).await {
                Ok(acquired) => acquired,
                Err(_elapsed) => return Err(queue_timeout(ctx, dl, "waiting for a slot")),
            }
        }
    };
    let Ok(permit) = acquired else {
        stats.fold_failure();
        tracing::warn!(req = ctx.id, "rejected — server shutting down");
        return Err(Box::new(json_error(
            StatusCode::SERVICE_UNAVAILABLE,
            "server shutting down".into(),
        )));
    };
    drop(queued);
    Ok(Slot {
        _permit: permit,
        _active: ActiveGuard::new(stats.clone()),
    })
}

/// The non-streaming generation both routes share: wait for a slot, run `job` on a blocking thread
/// holding it with the routed engine and the request's abort latch, and wait for it under the
/// deadline. Returns what `job` produced and whether the deadline cut it short. A failure is
/// already the response, counted and logged; `input` is the request field an over-long prompt's
/// error names.
async fn run_unary<T: Send + 'static>(
    entry: &ModelEntry,
    ctx: &ReqCtx,
    input: &'static str,
    job: impl FnOnce(&dyn ChatGenerator, &Arc<AtomicBool>) -> anyhow::Result<T> + Send + 'static,
) -> Result<(T, bool), Box<Response>> {
    let req_id = ctx.id;
    let slot = acquire_slot(entry, ctx).await?;
    let engine_arc = entry.engine.clone();
    // A dropped client drops the handler and its middleware lease, but this blocking generation
    // keeps running until its abort poll sees the cancel latch. The task's own lease is what keeps
    // idle exit from racing it.
    let activity = ctx.activity.clone();

    // Per-request abort latch. It lives OUT here, not inside the closure, so the deadline below can
    // reach it: the generator polls it in its decode loop, and that poll is the only way to stop a
    // `spawn_blocking` task early.
    let cancel = Arc::new(AtomicBool::new(false));
    let cancel_blk = cancel.clone();
    // A client that hangs up is noticed by hyper, which DROPS the handler future — and with it
    // this guard, which latches the abort so the generation stops and frees its slot instead of
    // running to `max_tokens` for nobody. On a normal return it latches a generation that has
    // already ended, which nothing reads.
    let _hangup = CancelOnDrop(cancel.clone());

    let mut handle = tokio::task::spawn_blocking(move || -> anyhow::Result<T> {
        let _slot = slot;
        let _activity = activity;
        let Some(engine) = engine_arc else {
            anyhow::bail!("no engine loaded");
        };
        job(&*engine, &cancel_blk)
    });

    // The deadline, and the ONE thing about it that is easy to get wrong.
    //
    // `tokio::time::timeout(d, handle).await` returning `Err` and being propagated to the client is
    // NOT a fix: the blocking task is not cancellable, so it would keep decoding, keep holding its
    // `OwnedSemaphorePermit`, and the `--parallel` slot — the entire reason for having a deadline —
    // would stay occupied while we reported failure. So the timeout is used only to WAKE US: on
    // expiry we latch the abort flag the generator polls and then go back to awaiting the SAME
    // join. The task ends at its next token boundary, the permit drops, and we still have every
    // delta it produced before then, which is what the client gets.
    //
    // No watchdog TASK on this path (unlike [`run_streamed`]): the handler is already awaiting the
    // join, so the timer can live inside its own future. Nothing to spawn means nothing to tear
    // down — the `Timeout` future is dropped by the `.await` that resolves it, whichever way it
    // went, and a request that finishes in 5 ms under an hour-long deadline leaves nothing behind.
    let mut deadline_hit = false;
    let joined = match ctx.deadline {
        None => handle.await,
        Some(dl) => match tokio::time::timeout_at(dl.at, &mut handle).await {
            Ok(joined) => joined,
            Err(_elapsed) => {
                deadline_hit = true;
                cancel.store(true, Ordering::Relaxed);
                tracing::warn!(
                    req = req_id,
                    timeout_s = dl.total.as_secs(),
                    "request deadline hit — returning the partial completion"
                );
                handle.await
            }
        },
    };
    match joined.map_err(anyhow::Error::from).and_then(|r| r) {
        Ok(out) => Ok((out, deadline_hit)),
        Err(e) => {
            ctx.stats.fold_failure();
            tracing::warn!(req = req_id, error = %e, "request failed");
            Err(Box::new(error_response(&e, input)))
        }
    }
}

/// One streamed generation's end of the SSE channel, handed by [`run_streamed`] to the route's job
/// on its blocking thread.
struct StreamJob {
    tx: tokio::sync::mpsc::UnboundedSender<Result<Event, Infallible>>,
    /// The request's abort latch, which the generator polls.
    cancel: Arc<AtomicBool>,
    /// Set by the deadline watchdog. Separate from `cancel` because `cancel` is ALSO latched by a
    /// client disconnect, and the finish chunk must not report a timeout as a hangup or vice versa.
    deadline_hit: Arc<AtomicBool>,
    /// Closes the stream exactly once, however the job ends — see [`DoneGuard`].
    done: DoneGuard,
    /// The routed model's generator; `None` on a headless state.
    engine: Option<Arc<dyn ChatGenerator>>,
}

impl StreamJob {
    /// Send one frame. A failed send means the receiver (the client's stream) is gone: latch the
    /// abort so the decode loop stops at its next poll and returns the slot.
    fn send(&self, ev: Event) {
        if self.tx.send(Ok(ev)).is_err() {
            self.cancel.store(true, Ordering::Relaxed);
        }
    }

    /// The finish reason to report for a generation that ended with `finish`. The generator saw
    /// only an abort when the deadline fired and reports `Stop`, so the deadline relabels it
    /// "length" — the budget ran out, the model did not finish.
    fn finish(&self, finish: Finish) -> Finish {
        if self.deadline_hit.load(Ordering::Relaxed) {
            Finish::Length
        } else {
            finish
        }
    }

    /// Report a failed generation as the stream's terminal frame. A mid-stream failure is NOT a
    /// clean `stop` — the error frame lets the client tell this apart from success (matching the
    /// non-streaming 500). `[DONE]` still follows, via `DoneGuard` (audit finding 1). A request's
    /// own fault carries the same typed error the non-streaming path answers with a 400, so a
    /// client can tell it from a crash; `input` is the field an over-long prompt's error names.
    fn fail(&mut self, e: &anyhow::Error, input: &'static str) {
        match request_error_body(e, input) {
            Some(body) => self.done.fail_with(body, &e.to_string()),
            None => self.done.fail(&e.to_string()),
        }
    }
}

/// The streaming generation both routes share: wait for a slot, then hand `job` a [`StreamJob`]
/// on a blocking thread holding it, and answer with the SSE stream the job writes into.
async fn run_streamed(
    entry: &ModelEntry,
    ctx: &ReqCtx,
    job: impl FnOnce(StreamJob) + Send + 'static,
) -> Response {
    // UNBOUNDED on purpose. The generator's `on_delta` callback is invoked from inside the decode
    // loop — which, under `--parallel N`, is holding the GPU baton. A bounded channel would make a
    // slow (or stalled) SSE client apply backpressure straight into that callback, so ONE
    // non-draining client would block the GPU step it is inside of and stall every OTHER sequence
    // behind it: precisely the head-of-line blocking this whole change exists to remove. Decoupling
    // the socket from the decode loop lets a slow or stalled client buffer up to `max_tokens_cap`
    // serialized JSON SSE chunks per request (tens of MiB at the 128k default cap), which is the
    // trade made to keep the shared decode loop unblocked.
    let (tx, rx) = tokio::sync::mpsc::unbounded_channel::<Result<Event, Infallible>>();

    // Same per-model admission gate as the non-streaming path. Taken BEFORE the SSE response is
    // returned, so a queued client simply waits for its first byte rather than being handed an
    // open-but-silent stream.
    let slot = match acquire_slot(entry, ctx).await {
        Ok(slot) => slot,
        Err(resp) => return *resp,
    };

    // Per-request abort latch: set when the client disconnects and polled by the generator's
    // decode loop so it stops promptly and frees the GPU slot instead of running to `max_tokens`
    // into a dead socket (audit finding 2). A failed send ([`StreamJob::send`]) notices the
    // hang-up only at the next delta; [`cancel_on_hangup`] notices it as it happens — during a
    // long prefill, or while the stop matcher holds output back, no delta is being sent at all.
    let cancel = Arc::new(AtomicBool::new(false));
    let hangup_done = cancel_on_hangup(&tx, cancel.clone());

    // Wall-clock deadline. Unlike the non-streaming path, nothing here awaits the generation's join
    // — the SSE response is returned as soon as the stream exists — so the timer needs its own
    // task, and that task needs an off switch. [`arm_deadline_at`] hands back a sender whose DROP
    // is that switch; it is moved into the blocking closure below, so the watchdog dies with the
    // generation (normally or by panic) instead of accumulating one sleeper per request.
    let deadline_hit = Arc::new(AtomicBool::new(false));
    let done_tx = ctx
        .deadline
        .map(|dl| arm_deadline_at(dl.at, dl.total, cancel.clone(), deadline_hit.clone()));

    let engine = entry.engine.clone();
    let activity = ctx.activity.clone();
    let (req_id, stats) = (ctx.id, ctx.stats.clone());
    tokio::task::spawn_blocking(move || {
        // Held for exactly this generation; freed for the next queued request on return. The
        // `active` gauge is released by the same return (or unwind).
        let _slot = slot;
        // And the same for idle exit: the lease outlives a client that stops reading.
        let _activity = activity;
        // Disarms the deadline watchdog when this task ends — see [`arm_deadline_at`]. `None` when
        // no deadline was configured, in which case there is no watchdog to disarm.
        let _done_tx = done_tx;
        // Likewise ends the hang-up watcher, whose sender clone would otherwise hold the stream
        // open.
        let _hangup_done = hangup_done;
        // The job owns the `DoneGuard`, which closes the stream exactly once however the job ends.
        // It emits `[DONE]` always, and — unless `settled()` says a terminal frame already went
        // out — reports the generation as a failure. Both matter on an unwinding panic, which
        // skips the job's own error handling (B23).
        let done = DoneGuard {
            tx: tx.clone(),
            req_id,
            stats,
            settled: false,
        };
        job(StreamJob {
            tx,
            cancel,
            deadline_hit,
            done,
            engine,
        });
    });

    // Bridge the mpsc receiver to an async Stream for axum's Sse.
    let stream = futures_util::stream::unfold(rx, |mut rx| async move {
        rx.recv().await.map(|item| (item, rx))
    });

    let sse = Sse::new(stream);
    match ctx.keep_alive {
        Some(d) => sse.keep_alive(KeepAlive::new().interval(d)).into_response(),
        None => sse.into_response(),
    }
}

// ---------------------------------------------------------------------------
// Non-streaming path
// ---------------------------------------------------------------------------

async fn non_streaming(
    entry: ModelEntry,
    prepared: Option<PreparedRequest>,
    messages: Vec<ChatMessage>,
    tools: Option<serde_json::Value>,
    tool_choice: Option<String>,
    params: GenParams,
    ctx: ReqCtx,
) -> Response {
    let cid_blk = ctx.cid.clone();
    let stats_blk = ctx.stats.clone();
    let want_logprobs = params.logprobs;

    let ran = run_unary(&entry, &ctx, CHAT_INPUT, move |engine, cancel| {
        let mut reasoning = String::new();
        let mut content = String::new();
        let mut tool_calls: Vec<OAIToolCall> = Vec::new();
        let mut logprobs: Vec<infr_engine::TokenLogprob> = Vec::new();
        // Per-request tally: plain locals, folded into the shared counters once at the end.
        let mut tally = ReqTally::new();

        let outcome = generate(
            engine,
            prepared,
            &messages,
            tools.as_ref(),
            tool_choice.as_deref(),
            &params,
            cancel,
            &mut |delta| match delta {
                Delta::Reasoning(t) => {
                    tally.on_text_delta(&stats_blk);
                    reasoning.push_str(&t);
                }
                Delta::Content(t) => {
                    tally.on_text_delta(&stats_blk);
                    content.push_str(&t);
                }
                Delta::ToolCall { name, arguments } => {
                    let idx = tool_calls.len();
                    tool_calls.push(OAIToolCall {
                        index: idx,
                        id: tool_call_id(&cid_blk, idx),
                        kind: "function",
                        function: OAIFunction { name, arguments },
                    });
                }
                Delta::Logprob(t) => logprobs.push(t),
            },
        )?;

        Ok((reasoning, content, tool_calls, logprobs, outcome, tally))
    })
    .await;
    let ((reasoning, content, tool_calls, logprobs, outcome, tally), deadline_hit) = match ran {
        Ok(ran) => ran,
        Err(resp) => return *resp,
    };
    let ReqCtx {
        id: req_id,
        cid,
        model_id,
        created,
        stream,
        stats,
        ..
    } = ctx;

    // A deadline hit is a TRUNCATION, not a failure: the client keeps the partial reply (a 500
    // would throw away work it can use) and `finish_reason` says "length", which is OpenAI's
    // reason for a completion that ran out of budget.
    //
    // It has to be decided here because the generator cannot know. From inside the decode loop,
    // the latch we set is indistinguishable from any other abort, so it reports a clean
    // `Finish::Stop` — and "stop" tells the client the model finished its thought, which would be
    // a lie. Only the handler that armed the deadline knows it fired.
    //
    // A tool call still wins, as it does for every other reason: the call was emitted whole, and a
    // client that gets `tool_calls` can act on it.
    let finish = if !tool_calls.is_empty() {
        Finish::ToolCalls
    } else if deadline_hit {
        Finish::Length
    } else {
        outcome.finish
    };
    // Fold the request's tallies in ONCE, here, and log its completion line.
    let rec = tally.finish(outcome, finish);
    stats.fold_completion(&rec);
    log_request_done(req_id, &model_id, stream, &rec);
    Json(ChatCompletionResponse {
        id: cid,
        object: "chat.completion",
        created,
        model: model_id,
        choices: vec![CompletionChoice {
            index: 0,
            message: AssistantMessage {
                role: "assistant",
                content: if content.is_empty() {
                    None
                } else {
                    Some(content.clone())
                },
                reasoning_content: if reasoning.is_empty() {
                    None
                } else {
                    Some(reasoning)
                },
                tool_calls: if tool_calls.is_empty() {
                    None
                } else {
                    Some(tool_calls)
                },
            },
            logprobs: want_logprobs.then(|| ChatLogprobs::from_tokens(&logprobs)),
            finish_reason: finish.as_str().into(),
        }],
        usage: UsageInfo::from_outcome(&outcome),
    })
    .into_response()
}

// ---------------------------------------------------------------------------
// Streaming path (SSE)
// ---------------------------------------------------------------------------

async fn streaming(
    entry: ModelEntry,
    prepared: Option<PreparedRequest>,
    messages: Vec<ChatMessage>,
    tools: Option<serde_json::Value>,
    tool_choice: Option<String>,
    params: GenParams,
    ctx: ReqCtx,
) -> Response {
    // The job's own copy: it runs on the blocking thread, past this borrow of `ctx`.
    let ReqCtx {
        id: req_id,
        cid,
        model_id,
        created,
        stream,
        include_usage,
        stats,
        ..
    } = ctx.clone();

    run_streamed(&entry, &ctx, move |mut job| {
        // First chunk: role delta (mirrors the Python shim's opening chunk).
        job.send(sse_chunk(
            &cid,
            &model_id,
            created,
            DeltaPayload {
                role: Some("assistant".into()),
                ..Default::default()
            },
            None,
            None,
        ));

        let Some(engine) = job.engine.clone() else {
            // `fail` sends the error frame, folds the statistic and logs; `DoneGuard` then
            // closes the stream with `[DONE]`.
            job.done.fail("no engine loaded");
            return;
        };

        let mut tc_index = 0usize;
        let mut saw_tool_call = false;
        // Log probabilities wait here for the content delta they belong to. The splitter emits
        // each answer token's entry just before the delta carrying its text, so a chunk carries
        // both together.
        let mut pending_logprobs: Vec<infr_engine::TokenLogprob> = Vec::new();
        // Per-request tally: plain locals inside the generation, folded in once below.
        let mut tally = ReqTally::new();

        let res = generate(
            &*engine,
            prepared,
            &messages,
            tools.as_ref(),
            tool_choice.as_deref(),
            &params,
            &job.cancel,
            &mut |delta| {
                let payload = match delta {
                    Delta::Logprob(t) => {
                        pending_logprobs.push(t);
                        return;
                    }
                    Delta::Reasoning(t) => {
                        tally.on_text_delta(&stats);
                        DeltaPayload {
                            reasoning_content: Some(t),
                            ..Default::default()
                        }
                    }
                    Delta::Content(t) => {
                        tally.on_text_delta(&stats);
                        DeltaPayload {
                            content: Some(t),
                            ..Default::default()
                        }
                    }
                    Delta::ToolCall { name, arguments } => {
                        let tc = OAIToolCall {
                            index: tc_index,
                            id: tool_call_id(&cid, tc_index),
                            kind: "function",
                            function: OAIFunction { name, arguments },
                        };
                        tc_index += 1;
                        saw_tool_call = true;
                        DeltaPayload {
                            tool_calls: Some(vec![tc]),
                            ..Default::default()
                        }
                    }
                };
                let logprobs = if pending_logprobs.is_empty() {
                    None
                } else {
                    Some(ChatLogprobs::from_tokens(&std::mem::take(
                        &mut pending_logprobs,
                    )))
                };
                job.send(sse_chunk(&cid, &model_id, created, payload, logprobs, None));
            },
        );

        match res {
            Ok(outcome) => {
                // Same honesty rule as the non-streaming path: a deadline is "length", and a
                // tool call still wins.
                let finish = if saw_tool_call {
                    Finish::ToolCalls
                } else {
                    job.finish(outcome.finish)
                };
                // Finish chunk: empty delta + finish_reason. Entries a generator emitted with no
                // text after them ride here rather than being lost.
                let last_logprobs = if pending_logprobs.is_empty() {
                    None
                } else {
                    Some(ChatLogprobs::from_tokens(&pending_logprobs))
                };
                job.send(sse_chunk(
                    &cid,
                    &model_id,
                    created,
                    DeltaPayload::default(),
                    last_logprobs,
                    Some(finish.as_str().into()),
                ));
                if include_usage {
                    job.send(sse_usage_chunk(&cid, &model_id, created, &outcome));
                }
                // Fold the request's tallies in ONCE, here, and log its completion line. The
                // finish chunk above IS this stream's terminal frame, so the guard must not
                // also report a failure when it drops.
                let rec = tally.finish(outcome, finish);
                stats.fold_completion(&rec);
                log_request_done(req_id, &model_id, stream, &rec);
                job.done.settled();
            }
            Err(e) => job.fail(&e, CHAT_INPUT),
        }
        // `DoneGuard` drops with the job (or on an unwinding panic). It sends `[DONE]`, and if
        // nothing above settled the stream it first reports the request as failed (B23).
    })
    .await
}

// ---------------------------------------------------------------------------
// Private helpers
// ---------------------------------------------------------------------------

/// Closes the SSE stream exactly once when it drops, from the normal end of the generation OR from
/// an unwinding panic inside the decode closure.
///
/// Two jobs, and the second one exists because the first was not enough:
///
/// 1. `[DONE]` is ALWAYS the final frame. A strict SSE client blocks until it sees the sentinel, so
///    a swallowed panic must never leave it unsent (audit finding 1).
/// 2. A generation that never reached its terminal frame is reported AS A FAILURE — error frame,
///    `fold_failure`, and a `warn!` carrying the `req` id.
///
/// The streaming path discards its `spawn_blocking` join handle, so a panic in
/// `ChatGenerator::chat` unwinds past the `match res` and the `Err` arm never runs. Before this
/// guard owned the failure path, the wire showed the role chunk and then `[DONE]` with no error
/// frame and no terminal `finish_reason` — indistinguishable from a short success — while
/// `interval_failed` AND `interval_completed` both stayed zero, so the throughput line under-
/// reported the failure and the completion at once (backlog B23, proved).
///
/// [`Self::settled`] is what separates the two cases. Every path that produces its own terminal
/// frame calls it; anything that unwinds or returns early does not, and the guard speaks for it.
/// A flag rather than `std::thread::panicking()` because an early `return` is not a panic and still
/// leaves the stream unterminated.
struct DoneGuard {
    tx: tokio::sync::mpsc::UnboundedSender<Result<Event, Infallible>>,
    /// The request id, so the failure this guard reports joins its `request start` line.
    req_id: u64,
    stats: Arc<ServeStats>,
    /// Set by [`Self::settled`] once a terminal frame is out and the tallies are folded.
    settled: bool,
}

impl DoneGuard {
    /// The generation reached a terminal frame and folded its own tallies — the guard should send
    /// nothing but `[DONE]`.
    fn settled(&mut self) {
        self.settled = true;
    }

    /// Report this request as failed, exactly once: terminal error frame, `fold_failure`, `warn!`.
    ///
    /// The ONE place a streaming failure is recorded, so the wire frame, the statistic and the log
    /// line cannot drift apart or be emitted twice. Called explicitly by the paths that know why
    /// they failed, and by [`Drop`] for the paths that never got the chance.
    fn fail(&mut self, msg: &str) {
        self.fail_with(error_body(msg, "server_error"), msg);
    }

    /// [`Self::fail`] with an error body other than the generic `server_error` one; `msg` is what
    /// the log line says.
    fn fail_with(&mut self, body: serde_json::Value, msg: &str) {
        if self.settled {
            return;
        }
        self.settled = true;
        // A failed send just means the client is already gone; the accounting still has to be
        // right, so the fold and the log are NOT conditional on it.
        let _ = self.tx.send(Ok(sse_error_event(&body)));
        self.stats.fold_failure();
        tracing::warn!(req = self.req_id, error = msg, "request failed");
    }
}

impl Drop for DoneGuard {
    fn drop(&mut self) {
        self.fail("internal error: generation ended without a terminal frame");
        let _ = self.tx.send(Ok(Event::default().data("[DONE]")));
    }
}

/// The OpenAI error envelope — `{"error": {"message": .., "type": ..}}` — that every failure this
/// server reports is wrapped in, whether it leaves as an HTTP body or as an SSE frame.
///
/// This is a WIRE format: clients (the OpenAI SDKs, `curl | jq .error.message`) match on the outer
/// key and on `type`, and two tests pin the shape. It was spelled out inline at three call sites,
/// two of which were character-for-character identical; the third ([`param_error`]) adds `param` and
/// `code` on top rather than being a different envelope. Building the common two fields here means
/// a renamed key cannot reach only some of the responses.
fn error_body(msg: &str, ty: &str) -> serde_json::Value {
    serde_json::json!({"error": {"message": msg, "type": ty}})
}

/// A terminal SSE error frame: `data: {"error":{...}}`. Distinguishable from a normal
/// `chat.completion.chunk` and from `[DONE]`, so a client can tell a mid-stream failure apart from a
/// clean completion (audit finding 1).
fn sse_error_event(body: &serde_json::Value) -> Event {
    Event::default().data(body.to_string())
}

/// Serialize a delta payload into an SSE event carrying a `chat.completion.chunk`.
fn sse_chunk(
    cid: &str,
    model: &str,
    created: i64,
    delta: DeltaPayload,
    logprobs: Option<ChatLogprobs>,
    finish_reason: Option<String>,
) -> Event {
    let chunk = ChatCompletionChunk {
        id: cid.to_owned(),
        object: "chat.completion.chunk",
        created,
        model: model.to_owned(),
        choices: vec![ChunkChoice {
            index: 0,
            delta,
            logprobs,
            finish_reason,
        }],
        usage: None,
    };
    Event::default()
        .json_data(chunk)
        .expect("ChatCompletionChunk always serializes")
}

/// The `stream_options.include_usage` chunk: the whole request's `usage`, and an empty `choices`
/// array, sent after the finish chunk and before `[DONE]`.
fn sse_usage_chunk(cid: &str, model: &str, created: i64, outcome: &ChatOutcome) -> Event {
    let chunk = ChatCompletionChunk {
        id: cid.to_owned(),
        object: "chat.completion.chunk",
        created,
        model: model.to_owned(),
        choices: Vec::new(),
        usage: Some(UsageInfo::from_outcome(outcome)),
    };
    Event::default()
        .json_data(chunk)
        .expect("ChatCompletionChunk always serializes")
}

fn json_error(status: StatusCode, msg: String) -> Response {
    (status, Json(error_body(&msg, "server_error"))).into_response()
}

/// An `invalid_request_error` — the request is at fault and resending it unchanged will not help.
/// `param` names the offending field and `code` is OpenAI's machine-readable reason, where there
/// is one (`null` otherwise).
///
/// Two fields on top of the shared [`error_body`], and they are deliberately absent from the
/// server-error responses rather than emitted as nulls there: `param` only means something when a
/// specific request field is at fault, and OpenAI's own 5xx bodies carry neither. `code` is
/// present even when null because SDKs read `error.code` on a 4xx. Appending them keeps the key
/// order (`message`, `type`, `param`, `code`) the responses have always had; `serde_json`'s
/// `preserve_order` makes that order observable on the wire.
fn invalid_request(
    status: StatusCode,
    param: Option<&str>,
    code: Option<&str>,
    msg: String,
) -> Response {
    (status, Json(invalid_request_body(param, code, &msg))).into_response()
}

/// The body of [`invalid_request`], for the SSE error frame as well as the HTTP response.
fn invalid_request_body(param: Option<&str>, code: Option<&str>, msg: &str) -> serde_json::Value {
    let mut body = error_body(msg, "invalid_request_error");
    body["error"]["param"] = serde_json::json!(param);
    body["error"]["code"] = serde_json::json!(code);
    body
}

/// The over-long-prompt error, identical on both paths: a `400` body, or a streamed error frame.
/// `input` is the request field the prompt came from — `messages`, or a raw completion's `prompt`.
fn context_length_body(c: &ContextLengthExceeded, input: &str) -> serde_json::Value {
    invalid_request_body(Some(input), Some("context_length_exceeded"), &c.message)
}

/// The `400` body for a generator error that is the request's fault — an over-long prompt, or a
/// [`ParamError`] the generator could not honour — or `None` for a failure of the server's own.
/// `input` is as for [`context_length_body`].
fn request_error_body(e: &anyhow::Error, input: &str) -> Option<serde_json::Value> {
    if let Some(c) = e.downcast_ref::<ContextLengthExceeded>() {
        return Some(context_length_body(c, input));
    }
    e.downcast_ref::<ParamError>()
        .map(|p| invalid_request_body(Some(p.param), None, &p.message))
}

/// A generator error as an HTTP response: its typed body with a `400`, else a `500`.
fn error_response(e: &anyhow::Error, input: &str) -> Response {
    match request_error_body(e, input) {
        Some(body) => (StatusCode::BAD_REQUEST, Json(body)).into_response(),
        None => json_error(StatusCode::INTERNAL_SERVER_ERROR, e.to_string()),
    }
}

/// A body the JSON extractor refused. Malformed JSON and wrong field types are a `400` (not axum's
/// default `422`, which no OpenAI client expects); a body over the size limit keeps its `413` and a
/// missing JSON content type its `415`, because those say something a client can fix differently.
fn body_rejection(e: JsonRejection) -> Response {
    let status = match e.status() {
        s @ (StatusCode::PAYLOAD_TOO_LARGE | StatusCode::UNSUPPORTED_MEDIA_TYPE) => s,
        _ => StatusCode::BAD_REQUEST,
    };
    invalid_request(status, None, None, e.body_text())
}

/// OpenAI-shaped 400 for a bad request parameter (`invalid_request_error`, with the offending
/// `param` named). NOT a clamp and NOT a panic — see [`GenParams::from_request`].
fn param_error(param: Option<&str>, msg: String) -> Response {
    invalid_request(StatusCode::BAD_REQUEST, param, None, msg)
}

/// Process-monotonic tie-breaker so two requests in the SAME millisecond (routine under
/// `--parallel N`) never mint the same completion `id` — which also keeps the tool-call ids
/// [`tool_call_id`] derives from it distinct (audit finding 4).
static ID_COUNTER: AtomicU64 = AtomicU64::new(0);

fn make_id() -> String {
    let ms = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .unwrap_or_default()
        .as_millis();
    let seq = ID_COUNTER.fetch_add(1, Ordering::Relaxed);
    format!("chatcmpl-{ms}-{seq}")
}

/// Length of a tool-call id, and its alphabet below: the shape Mistral's chat template demands of
/// every replayed `tool_calls[].id` (it `raise_exception`s on anything else), which OpenAI clients
/// treat as an opaque string. One shape for every model keeps a replayed id valid whichever
/// template renders the next turn.
const TOOL_CALL_ID_LEN: usize = 9;
const TOOL_CALL_ID_ALPHABET: &[u8] =
    b"0123456789ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz";

/// The wire id of the `idx`-th tool call in completion `cid`: a hash of the pair, spelled in
/// [`TOOL_CALL_ID_ALPHABET`]. Deterministic, so the streaming and non-streaming paths agree, and
/// distinct across completions because `cid` is (see [`make_id`]).
fn tool_call_id(cid: &str, idx: usize) -> String {
    use std::hash::{DefaultHasher, Hash, Hasher};
    let mut h = DefaultHasher::new();
    (cid, idx).hash(&mut h);
    let mut n = h.finish();
    let base = TOOL_CALL_ID_ALPHABET.len() as u64;
    (0..TOOL_CALL_ID_LEN)
        .map(|_| {
            let c = TOOL_CALL_ID_ALPHABET[(n % base) as usize] as char;
            n /= base;
            c
        })
        .collect()
}

/// Default ceiling for `max_tokens`/`max_completion_tokens` when `INFR_MAX_TOKENS_CAP` is unset —
/// generous (128k) but finite, so one request cannot pin a slot for an absurd budget.
const DEFAULT_MAX_TOKENS_CAP: u32 = 131_072;

/// The configured `max_tokens` ceiling: `serve.max_tokens_cap` (`INFR_MAX_TOKENS_CAP`) if a
/// positive integer, else [`DEFAULT_MAX_TOKENS_CAP`]. Read per-request off the borrowed `Config`
/// the [`AppState`] owns (this used to be a per-request `std::env::var`).
///
/// The `> 0` guard stays HERE, at the accessor (R5): the env layer already drops a non-positive
/// `INFR_MAX_TOKENS_CAP`, but a config FILE can name the same field, and "must be a positive
/// integer, else the default" is this knob's grammar whatever layer supplied it.
fn max_tokens_cap(cfg: &Config) -> u32 {
    let cap = cfg.serve.max_tokens_cap;
    if cap > 0 {
        cap
    } else {
        DEFAULT_MAX_TOKENS_CAP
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
/// slot. `max_tokens_cap` bounds TOKENS, and its 128k default is many hours on a slow model. Why it
/// is OFF by default: firing mid-generation truncates a legitimate long reply, and only the operator
/// knows their model's token rate.
fn request_timeout(cfg: &Config) -> Option<Duration> {
    let secs = cfg.serve.request_timeout_secs;
    (secs > 0).then(|| Duration::from_secs(secs))
}

/// Arm a wall-clock deadline over a generation that OUTLIVES the handler — i.e. the streaming path,
/// where the SSE response is returned immediately and the `spawn_blocking` task keeps producing
/// into a channel with nobody awaiting its join.
///
/// **It sets the generator's abort latch; it does not cancel anything.** `spawn_blocking` tasks are
/// NOT cancellable: `tokio::time::timeout` around a `JoinHandle` only stops the caller waiting —
/// the blocking thread runs on, still holding its `OwnedSemaphorePermit`, so the slot the deadline
/// exists to reclaim is exactly the thing that is not reclaimed. Latching `cancel` instead drives
/// the mechanism the decode loop already polls (see [`ChatGenerator::chat`]): the generator stops at
/// its next token boundary, returns normally, and the permit drops on the way out.
///
/// `hit` is a SECOND flag rather than a re-read of `cancel`, because `cancel` is also latched by a
/// client disconnect — the finish reason must say "the budget ran out", not "the socket died". It
/// is stored BEFORE `cancel` so a decode loop that observes the abort and returns instantly still
/// finds the label set.
///
/// **Teardown.** The returned [`oneshot::Sender`](tokio::sync::oneshot::Sender) is the "generation
/// finished" signal: move it into the blocking task and let it DROP there. A dropped sender
/// resolves the receiver (with `Err`), the `select!` takes that arm, and the watchdog task ends —
/// so a server that has served a million requests holds zero sleeping tasks. Drop is the right
/// trigger rather than an explicit `send`: it also fires while UNWINDING from a panic inside the
/// decode closure, which an explicit send at the end of the happy path would skip, leaking one task
/// per panicking request. (`JoinHandle::abort` would work too, but the handler would then have to
/// own and remember to abort a handle across two exit paths; a value whose destructor IS the signal
/// cannot be forgotten.)
fn arm_deadline_at(
    at: tokio::time::Instant,
    total: Duration,
    cancel: Arc<AtomicBool>,
    hit: Arc<AtomicBool>,
) -> tokio::sync::oneshot::Sender<()> {
    let (done_tx, done_rx) = tokio::sync::oneshot::channel::<()>();
    tokio::spawn(async move {
        tokio::select! {
            _ = tokio::time::sleep_until(at) => {
                hit.store(true, Ordering::Relaxed);
                cancel.store(true, Ordering::Relaxed);
                tracing::warn!(timeout_s = total.as_secs(), "request deadline hit — aborting generation");
            }
            _ = done_rx => {}
        }
    });
    done_tx
}

#[cfg(test)]
fn arm_deadline(
    d: Duration,
    cancel: Arc<AtomicBool>,
    hit: Arc<AtomicBool>,
) -> tokio::sync::oneshot::Sender<()> {
    arm_deadline_at(tokio::time::Instant::now() + d, d, cancel, hit)
}

/// Latch `cancel` the moment the streaming client hangs up, i.e. when the SSE receiver `tx` feeds
/// is dropped — not at the next delta, which may be a whole prefill away.
///
/// Same teardown shape as [`arm_deadline_at`]: the returned sender is the "generation finished"
/// signal, moved into the blocking task and dropped there (also on unwind). The watcher holds a
/// clone of `tx`, and the SSE stream only ends once every sender is gone, so it MUST end with the
/// generation or a finished stream would never close.
fn cancel_on_hangup(
    tx: &tokio::sync::mpsc::UnboundedSender<Result<Event, Infallible>>,
    cancel: Arc<AtomicBool>,
) -> tokio::sync::oneshot::Sender<()> {
    let (done_tx, done_rx) = tokio::sync::oneshot::channel::<()>();
    let tx = tx.clone();
    tokio::spawn(async move {
        tokio::select! {
            _ = tx.closed() => cancel.store(true, Ordering::Relaxed),
            _ = done_rx => {}
        }
    });
    done_tx
}

/// Latches its flag when dropped — the non-streaming handler's hang-up signal (see [`non_streaming`]).
struct CancelOnDrop(Arc<AtomicBool>);

impl Drop for CancelOnDrop {
    fn drop(&mut self) {
        self.0.store(true, Ordering::Relaxed);
    }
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
        found.or(hit.then_some(i))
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
/// Dropping the empty entries is load-bearing and is NOT the `is_ok()` presence grammar every other
/// knob uses: `INFR_API_KEYS=` means "no auth", not "auth with the empty key". The env layer
/// already maps an empty value to `Some(None)`; the filter is kept here as well so a config FILE
/// saying `api_keys = [""]` means the same thing, and so an empty entry among real keys never
/// matches an empty bearer token.
fn configured_api_keys(cfg: &Config) -> Vec<&str> {
    cfg.serve
        .api_keys
        .iter()
        .flatten()
        .map(String::as_str)
        .filter(|k| !k.is_empty())
        .collect()
}

fn unix_ts() -> i64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .unwrap_or_default()
        .as_secs() as i64
}

/// Flatten a DTO `content` field (string OR content-part array) to a plain `String`.
///
/// Anything this server cannot put in the prompt is a [`ParamError`] on `messages` (a `400`), never
/// a silent drop or a JSON rendering: a `content` that is not a string, an array of parts or null,
/// and a part that is not text. Text-only models cannot read an `image_url`, `input_audio` or
/// `file` part, and answering as if the part were absent invents or ignores what it showed.
///
/// `null` (or no `content`) is empty text: an assistant turn that only carries `tool_calls` has
/// it. A `refusal` part (an assistant turn replayed from a refused reply) contributes its refusal
/// text, which is what that turn said; OpenAI defines it for assistant messages only, so any other
/// `role` is refused it like any other non-text part.
pub fn flatten_content(role: &str, v: &Option<serde_json::Value>) -> Result<String, ParamError> {
    let unsupported = |what: String| ParamError {
        param: "messages",
        message: format!("{what} is not supported yet"),
    };
    match v {
        None | Some(serde_json::Value::Null) => Ok(String::new()),
        Some(serde_json::Value::String(s)) => Ok(s.clone()),
        Some(serde_json::Value::Array(parts)) => {
            let mut out = String::new();
            for part in parts {
                let kind = part
                    .get("type")
                    .and_then(|t| t.as_str())
                    .ok_or_else(|| unsupported("a content part without a string `type`".into()))?;
                let field = match kind {
                    "text" => "text",
                    "refusal" if role == "assistant" => "refusal",
                    other => return Err(unsupported(format!("a `{other}` content part"))),
                };
                let text = part.get(field).and_then(|t| t.as_str()).ok_or_else(|| {
                    unsupported(format!(
                        "a `{kind}` content part without a string `{field}`"
                    ))
                })?;
                out.push_str(text);
            }
            Ok(out)
        }
        Some(other) => {
            let kind = match other {
                serde_json::Value::Bool(_) => "boolean",
                serde_json::Value::Number(_) => "number",
                _ => "object",
            };
            Err(unsupported(format!(
                "message content of JSON type {kind} (a string or an array of parts)"
            )))
        }
    }
}

fn dto_to_engine(dto: &ChatMessageDto) -> Result<ChatMessage, ParamError> {
    Ok(ChatMessage {
        role: dto.role.clone(),
        content: flatten_content(&dto.role, &dto.content)?,
        tool_calls: match dto.tool_calls.as_ref() {
            None | Some(serde_json::Value::Null) => None,
            Some(v) => parse_oai_tool_calls(v)?,
        },
        tool_call_id: dto.tool_call_id.clone(),
        name: dto.name.clone(),
    })
}

/// Convert an inbound OpenAI `tool_calls` array (`[{function:{name, arguments}}]`, where `arguments`
/// is a JSON STRING) into engine [`ToolCall`]s with `arguments` parsed to a `Value`. Returns `None`
/// for an empty array and a [`ParamError`] on `messages` when the field is not an array or an entry
/// lacks a non-empty string `function.name` (so a malformed call is refused instead of silently
/// dropped beside the `tool` message that answers it).
fn parse_oai_tool_calls(v: &serde_json::Value) -> Result<Option<Vec<ToolCall>>, ParamError> {
    let bad = |message: String| ParamError {
        param: CHAT_INPUT,
        message,
    };
    let arr = v
        .as_array()
        .ok_or_else(|| bad("message `tool_calls` must be an array".into()))?;
    if arr.is_empty() {
        return Ok(None);
    }
    let mut calls = Vec::with_capacity(arr.len());
    for (i, c) in arr.iter().enumerate() {
        let f = c.get("function").ok_or_else(|| {
            bad(format!(
                "tool_calls[{i}] has no non-empty string `function.name`"
            ))
        })?;
        let name = f
            .get("name")
            .and_then(|n| n.as_str())
            .filter(|s| !s.is_empty())
            .ok_or_else(|| {
                bad(format!(
                    "tool_calls[{i}] has no non-empty string `function.name`"
                ))
            })?
            .to_owned();
        let arguments = match f.get("arguments") {
            Some(serde_json::Value::String(s)) => {
                serde_json::from_str(s).unwrap_or(serde_json::Value::String(s.clone()))
            }
            Some(other) => other.clone(),
            None => serde_json::Value::Object(serde_json::Map::new()),
        };
        let id = c.get("id").and_then(|v| v.as_str()).map(str::to_owned);
        calls.push(ToolCall {
            name,
            arguments,
            id,
        });
    }
    Ok(Some(calls))
}

// ---------------------------------------------------------------------------
// Tests
// ---------------------------------------------------------------------------

#[cfg(test)]
mod tests {
    use super::*;
    use axum::{body::Body, http::Request};
    use http_body_util::BodyExt;
    use tower::ServiceExt;

    /// Router backed by a headless state — no Engine, so /health and /v1/models work
    /// but /v1/chat/completions would return 500.  That's fine: we never call it here.
    fn test_router() -> Router {
        build_router(AppState::headless(
            "test-model",
            Arc::new(Config::default()),
        ))
    }

    // --- HTTP endpoint tests (no Engine required) ---------------------------

    #[tokio::test]
    async fn test_health_returns_200() {
        let resp = test_router()
            .oneshot(
                Request::builder()
                    .uri("/health")
                    .body(Body::empty())
                    .unwrap(),
            )
            .await
            .unwrap();
        assert_eq!(resp.status(), StatusCode::OK);
    }

    /// A generator whose backend the test poisons.
    struct PoisonableGen(Arc<AtomicBool>);
    impl ChatGenerator for PoisonableGen {
        fn status(&self) -> GeneratorStatus {
            cpu_status()
        }

        fn vocab_size(&self) -> usize {
            TEST_VOCAB
        }

        fn poisoned(&self) -> bool {
            self.0.load(Ordering::SeqCst)
        }

        fn chat(
            &self,
            _messages: &[ChatMessage],
            _tools: Option<&serde_json::Value>,
            _tool_choice: Option<&str>,
            _params: &GenParams,
            _cancel: &Arc<AtomicBool>,
            _on_delta: &mut dyn FnMut(Delta),
        ) -> anyhow::Result<ChatOutcome> {
            anyhow::bail!("poisoned")
        }
    }

    #[tokio::test]
    async fn health_turns_503_with_no_body_once_any_hosted_backend_is_poisoned() {
        let flag = Arc::new(AtomicBool::new(false));
        let ok: Arc<dyn ChatGenerator> = Arc::new(EchoGen("ok"));
        let sick: Arc<dyn ChatGenerator> = Arc::new(PoisonableGen(flag.clone()));
        let mut cfg = Config::default();
        cfg.serve.api_keys = Some(vec!["s3cret".into()]);
        let router = build_router(AppState::multi(
            vec![("ok".into(), ok, 1), ("sick".into(), sick, 1)],
            Arc::new(cfg),
        ));
        let probe = |router: Router| async move {
            let resp = router
                .oneshot(
                    Request::builder()
                        .uri("/health")
                        .body(Body::empty())
                        .unwrap(),
                )
                .await
                .unwrap();
            let status = resp.status();
            let body = resp.into_body().collect().await.unwrap().to_bytes();
            (status, body)
        };
        let (status, body) = probe(router.clone()).await;
        assert_eq!(status, StatusCode::OK);
        assert!(body.is_empty());

        flag.store(true, Ordering::SeqCst);
        let (status, body) = probe(router).await;
        assert_eq!(status, StatusCode::SERVICE_UNAVAILABLE);
        assert!(body.is_empty());
    }

    #[tokio::test]
    async fn test_models_returns_200_with_expected_shape() {
        let resp = test_router()
            .oneshot(
                Request::builder()
                    .uri("/v1/models")
                    .body(Body::empty())
                    .unwrap(),
            )
            .await
            .unwrap();
        assert_eq!(resp.status(), StatusCode::OK);

        let bytes = resp.into_body().collect().await.unwrap().to_bytes();
        let json: serde_json::Value = serde_json::from_slice(&bytes).unwrap();

        assert_eq!(json["object"], "list");
        let card = &json["data"][0];
        assert_eq!(card["id"], "test-model");
        assert_eq!(card["object"], "model");
        assert_eq!(card["owned_by"], "local");
    }

    /// The vocabulary every test generator reports, for the `logit_bias` id check.
    const TEST_VOCAB: usize = 1000;

    /// What a test generator with nothing to say about its device reports.
    fn cpu_status() -> GeneratorStatus {
        GeneratorStatus {
            backend: "cpu",
            device: None,
            ctx_per_slot: None,
            memory: None,
        }
    }

    /// A stub generator that streams back exactly one content delta naming the model it belongs to,
    /// so a routing test can prove WHICH generator answered.
    pub(crate) struct EchoGen(pub(crate) &'static str);
    impl ChatGenerator for EchoGen {
        fn status(&self) -> GeneratorStatus {
            GeneratorStatus {
                backend: "vulkan",
                device: Some(format!("dev-{}", self.0)),
                ctx_per_slot: Some(4096),
                memory: Some(DeviceMemory {
                    total_bytes: 8 << 30,
                    available_bytes: 6 << 30,
                    device_total_bytes: 8 << 30,
                    limit_bytes: None,
                    live: true,
                    unified: false,
                }),
            }
        }

        fn vocab_size(&self) -> usize {
            TEST_VOCAB
        }

        fn chat(
            &self,
            _messages: &[ChatMessage],
            _tools: Option<&serde_json::Value>,
            _tool_choice: Option<&str>,
            _params: &GenParams,
            _cancel: &Arc<AtomicBool>,
            on_delta: &mut dyn FnMut(Delta),
        ) -> anyhow::Result<ChatOutcome> {
            on_delta(Delta::Content(format!("from:{}", self.0)));
            Ok(ChatOutcome {
                finish: Finish::Stop,
                prompt_tokens: 3,
                completion_tokens: 2,
                cached_tokens: 0,
            })
        }
    }

    /// A generator that reports one token's log probability and then its text.
    struct LogprobGen;
    impl ChatGenerator for LogprobGen {
        fn status(&self) -> GeneratorStatus {
            cpu_status()
        }

        fn vocab_size(&self) -> usize {
            TEST_VOCAB
        }

        fn supports_logprobs(&self) -> bool {
            true
        }

        fn chat(
            &self,
            _messages: &[ChatMessage],
            _tools: Option<&serde_json::Value>,
            _tool_choice: Option<&str>,
            params: &GenParams,
            _cancel: &Arc<AtomicBool>,
            on_delta: &mut dyn FnMut(Delta),
        ) -> anyhow::Result<ChatOutcome> {
            assert!(params.logprobs, "the server only asks when requested");
            let mut top = vec![infr_engine::TokenLogprobAlt {
                token: 9,
                text: "ho".into(),
                bytes: b"ho".to_vec(),
                logprob: -1.5,
            }];
            top.truncate(params.top_logprobs);
            on_delta(Delta::Logprob(infr_engine::TokenLogprob {
                token: 7,
                text: "hi".into(),
                bytes: b"hi".to_vec(),
                logprob: -0.25,
                top,
            }));
            on_delta(Delta::Content("hi".into()));
            Ok(ChatOutcome {
                finish: Finish::Stop,
                prompt_tokens: 1,
                completion_tokens: 1,
                cached_tokens: 0,
            })
        }
    }

    fn multi_router() -> Router {
        let a: Arc<dyn ChatGenerator> = Arc::new(EchoGen("alpha"));
        let b: Arc<dyn ChatGenerator> = Arc::new(EchoGen("beta"));
        build_router(AppState::multi(
            vec![("alpha".into(), a, 2), ("beta".into(), b, 2)],
            Arc::new(Config::default()),
        ))
    }

    #[tokio::test]
    async fn multi_models_are_all_listed() {
        let resp = multi_router()
            .oneshot(
                Request::builder()
                    .uri("/v1/models")
                    .body(Body::empty())
                    .unwrap(),
            )
            .await
            .unwrap();
        let bytes = resp.into_body().collect().await.unwrap().to_bytes();
        let json: serde_json::Value = serde_json::from_slice(&bytes).unwrap();
        let ids: Vec<&str> = json["data"]
            .as_array()
            .unwrap()
            .iter()
            .map(|c| c["id"].as_str().unwrap())
            .collect();
        assert_eq!(ids, vec!["alpha", "beta"]);
    }

    /// A request naming `beta` must be answered by beta's generator; an unknown name falls to the
    /// default (first-listed `alpha`). This is the whole multi-model routing contract.
    async fn chat_model_field(router: Router, requested: &str) -> (String, String) {
        let body =
            format!(r#"{{"model":"{requested}","messages":[{{"role":"user","content":"hi"}}]}}"#);
        let resp = router
            .oneshot(
                Request::builder()
                    .method("POST")
                    .uri("/v1/chat/completions")
                    .header("content-type", "application/json")
                    .body(Body::from(body))
                    .unwrap(),
            )
            .await
            .unwrap();
        assert_eq!(resp.status(), StatusCode::OK);
        let bytes = resp.into_body().collect().await.unwrap().to_bytes();
        let json: serde_json::Value = serde_json::from_slice(&bytes).unwrap();
        (
            json["model"].as_str().unwrap().to_string(),
            json["choices"][0]["message"]["content"]
                .as_str()
                .unwrap()
                .to_string(),
        )
    }

    #[tokio::test]
    async fn request_routes_to_named_model() {
        let (model, content) = chat_model_field(multi_router(), "beta").await;
        assert_eq!(model, "beta");
        assert_eq!(content, "from:beta");
    }

    #[tokio::test]
    async fn unknown_model_falls_to_default() {
        let (model, content) = chat_model_field(multi_router(), "does-not-exist").await;
        assert_eq!(model, "alpha");
        assert_eq!(content, "from:alpha");
    }

    // --- ChatRequest serde round-trip tests --------------------------------

    #[test]
    fn chat_request_string_content_deserializes() {
        let raw = r#"{"model":"m","messages":[{"role":"user","content":"hello"}]}"#;
        let req: ChatRequest = serde_json::from_str(raw).unwrap();
        assert_eq!(req.messages[0].role, "user");
        assert_eq!(
            flatten_content(&req.messages[0].role, &req.messages[0].content).unwrap(),
            "hello"
        );
        assert!(!req.stream);
        assert!(req.tools.is_none());
        assert!(req.max_tokens.is_none());
    }

    #[test]
    fn chat_request_array_content_deserializes_and_flattens() {
        let raw = r#"{
            "model": "m",
            "messages": [{
                "role": "user",
                "content": [
                    {"type":"text","text":"hello"},
                    {"type":"text","text":" world"}
                ]
            }]
        }"#;
        let req: ChatRequest = serde_json::from_str(raw).unwrap();
        assert_eq!(
            flatten_content(&req.messages[0].role, &req.messages[0].content).unwrap(),
            "hello world"
        );
    }

    #[test]
    fn chat_request_stream_flag() {
        let raw = r#"{"model":"m","messages":[],"stream":true}"#;
        let req: ChatRequest = serde_json::from_str(raw).unwrap();
        assert!(req.stream);
    }

    #[test]
    fn chat_request_with_tools_and_max_tokens() {
        let raw = r#"{
            "model":"m","messages":[],
            "tools":[{"type":"function","function":{"name":"bash","description":"run bash"}}],
            "max_tokens":512
        }"#;
        let req: ChatRequest = serde_json::from_str(raw).unwrap();
        // The whole array arrives as sent: it is handed to the chat template verbatim, so a field
        // lost or reshaped here is a tool the model is never told about.
        assert_eq!(
            req.tools,
            Some(serde_json::json!([
                {"type": "function", "function": {"name": "bash", "description": "run bash"}}
            ]))
        );
        assert_eq!(req.max_tokens, Some(512));
        assert_eq!(req.max_completion_tokens, None);
        assert_eq!(req.tool_choice, None);
        assert!(req.messages.is_empty());
    }

    #[test]
    fn chat_message_dto_with_tool_call_id_and_name() {
        let raw = r#"{"role":"tool","content":"result","tool_call_id":"tc_1","name":"bash"}"#;
        let msg: ChatMessageDto = serde_json::from_str(raw).unwrap();
        assert_eq!(msg.tool_call_id.as_deref(), Some("tc_1"));
        assert_eq!(msg.name.as_deref(), Some("bash"));
    }

    /// A replayed assistant `tool_calls[].id` survives into the engine message, so the chat
    /// template can pair it with the `tool` result's `tool_call_id`.
    #[test]
    fn replayed_tool_call_keeps_its_id() {
        let raw = r#"{"role":"assistant","content":null,"tool_calls":[
            {"id":"a1B2c3D4e","type":"function",
             "function":{"name":"bash","arguments":"{\"cmd\":\"ls\"}"}},
            {"type":"function","function":{"name":"noid","arguments":"{}"}}]}"#;
        let msg = dto_to_engine(&serde_json::from_str::<ChatMessageDto>(raw).unwrap()).unwrap();
        let calls = msg.tool_calls.expect("two calls parse");
        assert_eq!(calls[0].id.as_deref(), Some("a1B2c3D4e"));
        assert_eq!(calls[0].arguments, serde_json::json!({"cmd": "ls"}));
        assert_eq!(calls[1].id, None);
    }

    /// A float in a replayed tool call's arguments reaches the engine as the exact value the client
    /// sent, so the chat template prints the same digits back: whether the arguments come as a
    /// JSON string (the OpenAI shape) or as an object. Each of these lost its last digit when
    /// serde_json parsed without `float_roundtrip` (`1e-25` became `9.999999999999999e-26`).
    #[test]
    fn replayed_tool_call_floats_survive_exactly() {
        let floats = ["1e-25", "905046994.6356679", "2.5788702084023933e-304"];
        let args = format!(
            r#"{{"a":{},"b":{},"c":[{}]}}"#,
            floats[0], floats[1], floats[2]
        );
        for arguments in [serde_json::to_string(&args).unwrap(), args.clone()] {
            let raw = format!(
                r#"{{"role":"assistant","content":null,"tool_calls":[
                {{"type":"function","function":{{"name":"f","arguments":{arguments}}}}}]}}"#
            );
            let msg =
                dto_to_engine(&serde_json::from_str::<ChatMessageDto>(&raw).unwrap()).unwrap();
            let a = &msg.tool_calls.expect("one call")[0].arguments;
            let got = [&a["a"], &a["b"], &a["c"][0]].map(|v| v.as_f64().unwrap());
            let want = floats.map(|f| f.parse::<f64>().unwrap());
            assert_eq!(got.map(f64::to_bits), want.map(f64::to_bits), "{arguments}");
            // …and the prompt prints them back: bare (Python's `repr`) and through `tojson`.
            const PRINT: &str = "{% set a = messages[0].tool_calls[0].function.arguments %}\
                {{ a.a }} {{ a.b }} {{ a.c[0] }}|{{ a | tojson }}";
            let msgs = vec![serde_json::json!({"role": "assistant", "content": "",
                "tool_calls": [{"type": "function",
                                "function": {"name": "f", "arguments": a}}]})];
            let prompt = infr_chat::render_template(
                PRINT,
                msgs,
                serde_json::Value::Null,
                "",
                "",
                false,
                true,
            )
            .unwrap();
            assert_eq!(
                prompt,
                format!(
                    r#"{0} {1} {2}|{{"a": {0}, "b": {1}, "c": [{2}]}}"#,
                    floats[0], floats[1], floats[2]
                )
            );
        }
    }

    /// The ids `serve` hands out are ones every supported template accepts when the client replays
    /// them: Mistral's requires exactly nine alphanumerics. They are distinct per call and per
    /// completion, and the same (cid, index) always yields the same id.
    #[test]
    fn minted_tool_call_ids_are_template_safe_and_distinct() {
        let mut seen = std::collections::HashSet::new();
        for _ in 0..1000 {
            let cid = make_id();
            for idx in 0..4 {
                let id = tool_call_id(&cid, idx);
                assert_eq!(id.len(), TOOL_CALL_ID_LEN, "{id}");
                assert!(id.bytes().all(|b| b.is_ascii_alphanumeric()), "{id}");
                assert!(seen.insert(id.clone()), "duplicate tool-call id {id}");
                assert_eq!(id, tool_call_id(&cid, idx));
            }
        }
    }

    // --- Non-streaming response serialization tests ------------------------

    #[test]
    fn chat_completion_response_stop_serializes() {
        let resp = ChatCompletionResponse {
            id: "chatcmpl-test".into(),
            object: "chat.completion",
            created: 1000,
            model: "test-model".into(),
            choices: vec![CompletionChoice {
                index: 0,
                message: AssistantMessage {
                    role: "assistant",
                    content: Some("hello".into()),
                    reasoning_content: None,
                    tool_calls: None,
                },
                logprobs: None,
                finish_reason: "stop".into(),
            }],
            usage: UsageInfo {
                prompt_tokens: 10,
                completion_tokens: 5,
                total_tokens: 15,
                prompt_tokens_details: PromptTokensDetails { cached_tokens: 0 },
            },
        };
        let v: serde_json::Value = serde_json::to_value(&resp).unwrap();
        assert_eq!(v["object"], "chat.completion");
        assert_eq!(v["choices"][0]["finish_reason"], "stop");
        assert_eq!(v["choices"][0]["message"]["role"], "assistant");
        assert_eq!(v["choices"][0]["message"]["content"], "hello");
        // skip_serializing_if = None → field absent in JSON → serde_json gives Null on access
        assert!(v["choices"][0]["message"]["reasoning_content"].is_null());
        assert!(v["choices"][0]["message"]["tool_calls"].is_null());
    }

    #[test]
    fn chat_completion_response_with_reasoning_content() {
        let resp = ChatCompletionResponse {
            id: "id".into(),
            object: "chat.completion",
            created: 0,
            model: "m".into(),
            choices: vec![CompletionChoice {
                index: 0,
                message: AssistantMessage {
                    role: "assistant",
                    content: Some("answer".into()),
                    reasoning_content: Some("I thought about it".into()),
                    tool_calls: None,
                },
                logprobs: None,
                finish_reason: "stop".into(),
            }],
            usage: UsageInfo {
                prompt_tokens: 0,
                completion_tokens: 0,
                total_tokens: 0,
                prompt_tokens_details: PromptTokensDetails { cached_tokens: 0 },
            },
        };
        let v: serde_json::Value = serde_json::to_value(&resp).unwrap();
        assert_eq!(
            v["choices"][0]["message"]["reasoning_content"],
            "I thought about it"
        );
        assert_eq!(v["choices"][0]["message"]["content"], "answer");
    }

    #[test]
    fn chat_completion_response_tool_calls_finish_reason() {
        let resp = ChatCompletionResponse {
            id: "id".into(),
            object: "chat.completion",
            created: 0,
            model: "m".into(),
            choices: vec![CompletionChoice {
                index: 0,
                message: AssistantMessage {
                    role: "assistant",
                    content: None,
                    reasoning_content: None,
                    tool_calls: Some(vec![OAIToolCall {
                        index: 0,
                        id: "call_0".into(),
                        kind: "function",
                        function: OAIFunction {
                            name: "bash".into(),
                            arguments: r#"{"command":"ls"}"#.into(),
                        },
                    }]),
                },
                logprobs: None,
                finish_reason: "tool_calls".into(),
            }],
            usage: UsageInfo {
                prompt_tokens: 0,
                completion_tokens: 0,
                total_tokens: 0,
                prompt_tokens_details: PromptTokensDetails { cached_tokens: 0 },
            },
        };
        let v: serde_json::Value = serde_json::to_value(&resp).unwrap();
        assert_eq!(v["choices"][0]["finish_reason"], "tool_calls");
        let tc = &v["choices"][0]["message"]["tool_calls"][0];
        assert_eq!(tc["type"], "function");
        assert_eq!(tc["function"]["name"], "bash");
        assert_eq!(tc["function"]["arguments"], r#"{"command":"ls"}"#);
        assert_eq!(tc["index"], 0);
        // content: None serializes as null
        assert!(v["choices"][0]["message"]["content"].is_null());
    }

    // --- Streaming chunk serialization tests --------------------------------

    #[test]
    fn streaming_chunk_role_delta() {
        let chunk = ChatCompletionChunk {
            id: "id".into(),
            object: "chat.completion.chunk",
            created: 0,
            model: "m".into(),
            choices: vec![ChunkChoice {
                index: 0,
                delta: DeltaPayload {
                    role: Some("assistant".into()),
                    ..Default::default()
                },
                logprobs: None,
                finish_reason: None,
            }],
            usage: None,
        };
        let v: serde_json::Value = serde_json::to_value(&chunk).unwrap();
        assert_eq!(v["object"], "chat.completion.chunk");
        assert_eq!(v["choices"][0]["delta"]["role"], "assistant");
        // Other delta fields absent
        assert!(v["choices"][0]["delta"]["content"].is_null());
        assert!(v["choices"][0]["delta"]["reasoning_content"].is_null());
        assert!(v["choices"][0]["delta"]["tool_calls"].is_null());
        assert!(v["choices"][0]["finish_reason"].is_null());
    }

    #[test]
    fn streaming_chunk_content_delta() {
        let chunk = ChatCompletionChunk {
            id: "id".into(),
            object: "chat.completion.chunk",
            created: 0,
            model: "m".into(),
            choices: vec![ChunkChoice {
                index: 0,
                delta: DeltaPayload {
                    content: Some("hello".into()),
                    ..Default::default()
                },
                logprobs: None,
                finish_reason: None,
            }],
            usage: None,
        };
        let v: serde_json::Value = serde_json::to_value(&chunk).unwrap();
        assert_eq!(v["choices"][0]["delta"]["content"], "hello");
        assert!(v["choices"][0]["delta"]["role"].is_null());
    }

    #[test]
    fn streaming_chunk_reasoning_content_delta() {
        let chunk = ChatCompletionChunk {
            id: "id".into(),
            object: "chat.completion.chunk",
            created: 0,
            model: "m".into(),
            choices: vec![ChunkChoice {
                index: 0,
                delta: DeltaPayload {
                    reasoning_content: Some("thinking...".into()),
                    ..Default::default()
                },
                logprobs: None,
                finish_reason: None,
            }],
            usage: None,
        };
        let v: serde_json::Value = serde_json::to_value(&chunk).unwrap();
        assert_eq!(v["choices"][0]["delta"]["reasoning_content"], "thinking...");
        assert!(v["choices"][0]["delta"]["content"].is_null());
    }

    #[test]
    fn streaming_chunk_tool_call_delta() {
        let chunk = ChatCompletionChunk {
            id: "id".into(),
            object: "chat.completion.chunk",
            created: 0,
            model: "m".into(),
            choices: vec![ChunkChoice {
                index: 0,
                delta: DeltaPayload {
                    tool_calls: Some(vec![OAIToolCall {
                        index: 0,
                        id: "call_0".into(),
                        kind: "function",
                        function: OAIFunction {
                            name: "bash".into(),
                            arguments: r#"{"cmd":"ls"}"#.into(),
                        },
                    }]),
                    ..Default::default()
                },
                logprobs: None,
                finish_reason: None,
            }],
            usage: None,
        };
        let v: serde_json::Value = serde_json::to_value(&chunk).unwrap();
        let tc = &v["choices"][0]["delta"]["tool_calls"][0];
        assert_eq!(tc["index"], 0);
        assert_eq!(tc["type"], "function");
        assert_eq!(tc["function"]["name"], "bash");
    }

    #[test]
    fn streaming_chunk_finish_reason() {
        let chunk = ChatCompletionChunk {
            id: "id".into(),
            object: "chat.completion.chunk",
            created: 0,
            model: "m".into(),
            choices: vec![ChunkChoice {
                index: 0,
                delta: DeltaPayload::default(), // empty delta {}
                logprobs: None,
                finish_reason: Some("stop".into()),
            }],
            usage: None,
        };
        let v: serde_json::Value = serde_json::to_value(&chunk).unwrap();
        assert_eq!(v["choices"][0]["finish_reason"], "stop");
        // Empty delta: all fields None → absent in JSON
        assert!(v["choices"][0]["delta"]["content"].is_null());
        assert!(v["choices"][0]["delta"]["role"].is_null());
    }

    // --- /v1/models serialization test ------------------------------------

    #[test]
    fn models_response_serializes() {
        let resp = ModelsResponse {
            object: "list",
            data: vec![ModelCard {
                id: "my-model".into(),
                object: "model",
                owned_by: "local",
            }],
        };
        let v: serde_json::Value = serde_json::to_value(&resp).unwrap();
        assert_eq!(v["object"], "list");
        assert_eq!(v["data"][0]["id"], "my-model");
        assert_eq!(v["data"][0]["object"], "model");
        assert_eq!(v["data"][0]["owned_by"], "local");
    }

    // --- sampling param plumbing -------------------------------------------

    fn req(raw: &str) -> ChatRequest {
        serde_json::from_str(raw).unwrap()
    }

    #[test]
    fn absent_sampling_fields_stay_none() {
        // The whole point of Option-everything: a request that says nothing must not override the
        // process defaults (INFR_TEMP/TOP_K/TOP_P), i.e. today's behavior is preserved exactly.
        let p = GenParams::from_request(&req(
            r#"{"model":"m","messages":[{"role":"user","content":"hi"}]}"#,
        ))
        .unwrap();
        assert_eq!(p, GenParams::default());
    }

    #[test]
    fn sampling_fields_parse() {
        let p = GenParams::from_request(&req(
            r#"{"model":"m","messages":[],"temperature":0.0,"top_p":0.9,"top_k":40,"seed":42,
                "presence_penalty":0.5,"frequency_penalty":-0.25,"repeat_penalty":1.1,
                "repeat_last_n":128,"stop":["\n\n","END"]}"#,
        ))
        .unwrap();
        assert_eq!(p.temperature, Some(0.0));
        assert_eq!(p.top_p, Some(0.9));
        assert_eq!(p.top_k, Some(40));
        assert_eq!(p.seed, Some(42));
        assert_eq!(p.presence_penalty, Some(0.5));
        assert_eq!(p.frequency_penalty, Some(-0.25));
        assert_eq!(p.repeat_penalty, Some(1.1));
        assert_eq!(p.repeat_last_n, Some(128));
        assert_eq!(p.stop, vec!["\n\n".to_string(), "END".to_string()]);
    }

    #[test]
    fn unknown_fields_are_ignored_not_rejected() {
        let p = GenParams::from_request(&req(
            r#"{"model":"m","messages":[],"user":"bob","response_format":{"type":"text"}}"#,
        ))
        .unwrap();
        assert_eq!(p, GenParams::default());
    }

    /// The values of `n`, `logprobs`, `top_logprobs` and `logit_bias` that ask for nothing
    /// unsupported — one choice, no log probabilities, no bias, or `null` — are accepted.
    #[test]
    fn neutral_choice_and_logprob_fields_are_accepted() {
        for raw in [
            r#"{"model":"m","messages":[],"n":1,"logprobs":false,"top_logprobs":0,"logit_bias":{}}"#,
            r#"{"model":"m","messages":[],"n":null,"logprobs":null,"top_logprobs":null,
                "logit_bias":null,"min_p":null}"#,
        ] {
            let p = GenParams::from_request(&req(raw)).unwrap();
            assert_eq!(p, GenParams::default(), "{raw}");
        }
    }

    #[test]
    fn min_p_and_logit_bias_parse() {
        let p = GenParams::from_request(&req(r#"{"model":"m","messages":[],"min_p":0.05,
                "logit_bias":{"50256":-100,"7":3.5,"12":100}}"#))
        .unwrap();
        assert_eq!(p.min_p, Some(0.05));
        assert_eq!(p.logit_bias, vec![(7, 3.5), (12, 100.0), (50256, -100.0)]);
    }

    /// `0` is a canonical id, and a whole-number float `n` / `top_logprobs` reads as that integer
    /// (as OpenAI's own validation does): `n: 1.0` is one choice.
    #[test]
    fn zero_ids_and_whole_number_counts_are_accepted() {
        let p = GenParams::from_request(&req(
            r#"{"model":"m","messages":[],"n":1.0,"top_logprobs":0.0,"logit_bias":{"0":-1}}"#,
        ))
        .unwrap();
        assert_eq!(p.logit_bias, vec![(0, -1.0)]);
    }

    /// A `logit_bias` id is a token only below the routed model's vocabulary size.
    #[test]
    fn logit_bias_ids_are_checked_against_the_vocabulary() {
        let p = GenParams::from_request(&req(
            r#"{"model":"m","messages":[],"logit_bias":{"999":1,"3":-1}}"#,
        ))
        .unwrap();
        assert_eq!(p.check_vocab(1000), Ok(()));
        let e = p.check_vocab(999).unwrap_err();
        assert_eq!(e.param, "logit_bias");
        assert!(e.message.contains("999"), "{}", e.message);
    }

    #[test]
    fn max_completion_tokens_is_preferred_alias() {
        let p = GenParams::from_request(&req(r#"{"model":"m","messages":[],"max_tokens":10}"#))
            .unwrap();
        assert_eq!(p.max_tokens, Some(10));
        let p = GenParams::from_request(&req(
            r#"{"model":"m","messages":[],"max_completion_tokens":20}"#,
        ))
        .unwrap();
        assert_eq!(p.max_tokens, Some(20));
        // Both present: the new name wins.
        let p = GenParams::from_request(&req(
            r#"{"model":"m","messages":[],"max_tokens":10,"max_completion_tokens":20}"#,
        ))
        .unwrap();
        assert_eq!(p.max_tokens, Some(20));
    }

    #[test]
    fn logprobs_are_accepted_and_bounded() {
        let p = GenParams::from_request(&req(
            r#"{"model":"m","messages":[],"logprobs":true,"top_logprobs":5}"#,
        ))
        .unwrap();
        assert!(p.logprobs);
        assert_eq!(p.top_logprobs, 5);

        // llama.cpp's default: logprobs on with no `top_logprobs` reports 20 alternatives.
        let p = GenParams::from_request(&req(r#"{"model":"m","messages":[],"logprobs":true}"#))
            .unwrap();
        assert!(p.logprobs);
        assert_eq!(p.top_logprobs, MAX_TOP_LOGPROBS);

        let p = GenParams::from_request(&req(
            r#"{"model":"m","messages":[],"logprobs":true,"top_logprobs":0}"#,
        ))
        .unwrap();
        assert!(p.logprobs);
        assert_eq!(p.top_logprobs, 0);
    }

    #[test]
    fn stop_accepts_a_bare_string() {
        let p =
            GenParams::from_request(&req(r#"{"model":"m","messages":[],"stop":"\n"}"#)).unwrap();
        assert_eq!(p.stop, vec!["\n".to_string()]);
    }

    #[test]
    fn empty_stop_strings_are_dropped() {
        // An empty stop would match at position 0 of every step — kill it at the door.
        let p =
            GenParams::from_request(&req(r#"{"model":"m","messages":[],"stop":["",""]}"#)).unwrap();
        assert!(p.stop.is_empty());
    }

    #[test]
    fn invalid_values_are_param_errors_not_clamps() {
        for (raw, param) in [
            (
                r#"{"model":"m","messages":[],"temperature":-1}"#,
                "temperature",
            ),
            (
                r#"{"model":"m","messages":[],"temperature":3}"#,
                "temperature",
            ),
            (r#"{"model":"m","messages":[],"top_p":5}"#, "top_p"),
            (r#"{"model":"m","messages":[],"top_k":-2}"#, "top_k"),
            (r#"{"model":"m","messages":[],"top_k":2147483648}"#, "top_k"),
            (r#"{"model":"m","messages":[],"top_k":4294967296}"#, "top_k"),
            (
                r#"{"model":"m","messages":[],"presence_penalty":-3}"#,
                "presence_penalty",
            ),
            (
                r#"{"model":"m","messages":[],"frequency_penalty":9}"#,
                "frequency_penalty",
            ),
            (
                r#"{"model":"m","messages":[],"repeat_penalty":0}"#,
                "repeat_penalty",
            ),
            (
                r#"{"model":"m","messages":[],"repeat_penalty":1e-40}"#,
                "repeat_penalty",
            ),
            (
                r#"{"model":"m","messages":[],"repeat_last_n":-1}"#,
                "repeat_last_n",
            ),
            (
                r#"{"model":"m","messages":[],"repeat_last_n":1.5}"#,
                "repeat_last_n",
            ),
            (
                r#"{"model":"m","messages":[],"repeat_last_n":"64"}"#,
                "repeat_last_n",
            ),
            (
                r#"{"model":"m","messages":[],"repeat_last_n":2147483648}"#,
                "repeat_last_n",
            ),
            (
                r#"{"model":"m","messages":[],"repeat_last_n":18446744073709551615}"#,
                "repeat_last_n",
            ),
            (r#"{"model":"m","messages":[],"stop":[1,2]}"#, "stop"),
            (
                r#"{"model":"m","messages":[],"stop":["a","b","c","d","e"]}"#,
                "stop",
            ),
            (r#"{"model":"m","messages":[],"min_p":-0.1}"#, "min_p"),
            (r#"{"model":"m","messages":[],"min_p":1.5}"#, "min_p"),
            (
                r#"{"model":"m","messages":[],"logit_bias":[1]}"#,
                "logit_bias",
            ),
            (
                r#"{"model":"m","messages":[],"logit_bias":{"a":1}}"#,
                "logit_bias",
            ),
            (
                r#"{"model":"m","messages":[],"logit_bias":{"-1":1}}"#,
                "logit_bias",
            ),
            (
                r#"{"model":"m","messages":[],"logit_bias":{"5":"x"}}"#,
                "logit_bias",
            ),
            (
                r#"{"model":"m","messages":[],"logit_bias":{"5":100.5}}"#,
                "logit_bias",
            ),
            (
                r#"{"model":"m","messages":[],"logit_bias":{"5":-101}}"#,
                "logit_bias",
            ),
            (r#"{"model":"m","messages":[],"n":2}"#, "n"),
            (r#"{"model":"m","messages":[],"n":0}"#, "n"),
            (
                r#"{"model":"m","messages":[],"top_logprobs":3}"#,
                "top_logprobs",
            ),
            (
                r#"{"model":"m","messages":[],"top_logprobs":-1}"#,
                "top_logprobs",
            ),
            // Only canonical decimal ids: each of these names token 5 a second way, and together
            // they would stack past the bias range on one token.
            (
                r#"{"model":"m","messages":[],"logit_bias":{"+5":-100}}"#,
                "logit_bias",
            ),
            (
                r#"{"model":"m","messages":[],"logit_bias":{"05":-100}}"#,
                "logit_bias",
            ),
            (
                r#"{"model":"m","messages":[],"logit_bias":{" 5":-100}}"#,
                "logit_bias",
            ),
            (
                r#"{"model":"m","messages":[],"logit_bias":{"":-100}}"#,
                "logit_bias",
            ),
            // The same id twice, which a JSON object map would otherwise collapse to one.
            (
                r#"{"model":"m","messages":[],"logit_bias":{"5":-100,"5":-100}}"#,
                "logit_bias",
            ),
            (r#"{"model":"m","messages":[],"n":1.5}"#, "n"),
            (r#"{"model":"m","messages":[],"n":"1"}"#, "n"),
            (
                r#"{"model":"m","messages":[],"top_logprobs":0.5}"#,
                "top_logprobs",
            ),
            (
                r#"{"model":"m","messages":[],"top_logprobs":[]}"#,
                "top_logprobs",
            ),
            (
                r#"{"model":"m","messages":[],"logprobs":true,"top_logprobs":21}"#,
                "top_logprobs",
            ),
        ] {
            let e = GenParams::from_request(&req(raw)).unwrap_err();
            assert_eq!(e.param, param, "{raw}");
        }
    }

    #[tokio::test]
    async fn bad_temperature_returns_openai_shaped_400() {
        let resp = test_router()
            .oneshot(
                Request::builder()
                    .method("POST")
                    .uri("/v1/chat/completions")
                    .header("content-type", "application/json")
                    .body(Body::from(
                        r#"{"model":"m","messages":[{"role":"user","content":"hi"}],"temperature":-1}"#,
                    ))
                    .unwrap(),
            )
            .await
            .unwrap();
        assert_eq!(resp.status(), StatusCode::BAD_REQUEST);
        let bytes = resp.into_body().collect().await.unwrap().to_bytes();
        let v: serde_json::Value = serde_json::from_slice(&bytes).unwrap();
        assert_eq!(v["error"]["type"], "invalid_request_error");
        assert_eq!(v["error"]["param"], "temperature");
    }

    /// Subnormal positive `repeat_penalty` values whose reciprocal `1.0 / p` overflows to infinity
    /// are rejected as `400` naming `repeat_penalty` (matching llama.cpp), while normal positive
    /// values like `0.5` and `1.1` pass.
    #[tokio::test]
    async fn subnormal_repeat_penalty_is_rejected_and_normal_values_pass() {
        let subnormal = f32::MIN_POSITIVE / 4.0;
        assert!(subnormal > 0.0 && subnormal.is_finite() && !(1.0_f32 / subnormal).is_finite());
        let mut r = req(r#"{"model":"m","messages":[]}"#);
        r.repeat_penalty = Some(subnormal);
        assert_eq!(
            GenParams::from_request(&r).unwrap_err().param,
            "repeat_penalty"
        );

        let g: Arc<dyn ChatGenerator> = Arc::new(EchoGen("alpha"));
        for bad in ["1e-40", "1e-45"] {
            let body = format!(
                r#"{{"model":"m","messages":[{{"role":"user","content":"hi"}}],"repeat_penalty":{bad}}}"#
            );
            let resp = post_chat(router_for(g.clone()), &body).await;
            assert_eq!(resp.status(), StatusCode::BAD_REQUEST, "{body}");
            let v = body_json(resp).await;
            assert_eq!(v["error"]["type"], "invalid_request_error", "{body}");
            assert_eq!(v["error"]["param"], "repeat_penalty", "{body}");
        }
        for good in ["0.5", "1.1"] {
            let body = format!(
                r#"{{"model":"m","messages":[{{"role":"user","content":"hi"}}],"repeat_penalty":{good}}}"#
            );
            let resp = post_chat(router_for(g.clone()), &body).await;
            assert_eq!(resp.status(), StatusCode::OK, "{body}");
        }
    }

    /// Valid `repeat_last_n` values (`0`, `64`, `256`) reach the generator on
    /// `/v1/chat/completions`, and invalid values (`-1`, `1.5`, `"64"`) answer `400` naming
    /// `repeat_last_n`.
    #[tokio::test]
    async fn repeat_last_n_reaches_chat_generator_or_is_a_400() {
        #[derive(Default)]
        struct RepeatProbe(std::sync::Mutex<Vec<Option<usize>>>);
        impl ChatGenerator for RepeatProbe {
            fn status(&self) -> GeneratorStatus {
                cpu_status()
            }
            fn vocab_size(&self) -> usize {
                TEST_VOCAB
            }
            fn chat(
                &self,
                _messages: &[ChatMessage],
                _tools: Option<&serde_json::Value>,
                _tool_choice: Option<&str>,
                params: &GenParams,
                _cancel: &Arc<AtomicBool>,
                on_delta: &mut dyn FnMut(Delta),
            ) -> anyhow::Result<ChatOutcome> {
                self.0.lock().unwrap().push(params.repeat_last_n);
                on_delta(Delta::Content("ok".into()));
                Ok(ChatOutcome {
                    finish: Finish::Stop,
                    prompt_tokens: 1,
                    completion_tokens: 1,
                    cached_tokens: 0,
                })
            }
        }

        let probe = Arc::new(RepeatProbe::default());
        let router = router_for(probe.clone());
        for (raw, want) in [
            ("null", None),
            ("0", Some(0)),
            ("64", Some(64)),
            ("256", Some(256)),
        ] {
            let body = format!(
                r#"{{"model":"m","messages":[{{"role":"user","content":"hi"}}],"repeat_last_n":{raw}}}"#
            );
            let resp = post_chat(router.clone(), &body).await;
            assert_eq!(resp.status(), StatusCode::OK, "{body}");
            assert_eq!(
                probe.0.lock().unwrap().last().copied(),
                Some(want),
                "{body}"
            );
        }
        for bad in ["-1", "1.5", r#""64""#] {
            let body = format!(
                r#"{{"model":"m","messages":[{{"role":"user","content":"hi"}}],"repeat_last_n":{bad}}}"#
            );
            let resp = post_chat(router.clone(), &body).await;
            assert_eq!(resp.status(), StatusCode::BAD_REQUEST, "{body}");
            let v = body_json(resp).await;
            assert_eq!(v["error"]["type"], "invalid_request_error", "{body}");
            assert_eq!(v["error"]["param"], "repeat_last_n", "{body}");
        }
    }

    // --- StopMatcher: the token-boundary case -------------------------------

    /// Drive a matcher over a token sequence, returning (emitted text, hit).
    fn run_stops(stops: &[&str], pieces: &[&str]) -> (String, bool) {
        let mut m = StopMatcher::new(stops.iter().map(|s| s.to_string()).collect());
        let mut out = String::new();
        for p in pieces {
            out.push_str(&m.push(p));
            if m.hit() {
                break;
            }
        }
        if !m.hit() {
            out.push_str(&m.flush());
        }
        (out, m.hit())
    }

    #[test]
    fn stop_within_one_token_fires_and_is_excluded() {
        let (out, hit) = run_stops(&["END"], &["hello ", "END", " more"]);
        assert!(hit);
        assert_eq!(out, "hello ");
    }

    #[test]
    fn stop_split_across_two_tokens_still_fires() {
        // THE boundary case: "END" arrives as "E" + "ND". It must fire, and the partial "E" must
        // NEVER have been emitted.
        let (out, hit) = run_stops(&["END"], &["hello ", "E", "ND", " more"]);
        assert!(hit, "a stop split across tokens must fire");
        assert_eq!(out, "hello ", "no partial stop prefix may leak");
    }

    #[test]
    fn stop_split_across_three_tokens_still_fires() {
        let (out, hit) = run_stops(&["<|done|>"], &["a", "<|", "do", "ne", "|>", "b"]);
        assert!(hit);
        assert_eq!(out, "a");
    }

    #[test]
    fn double_newline_stop_split_across_tokens() {
        let (out, hit) = run_stops(&["\n\n"], &["line", "\n", "\n", "next"]);
        assert!(hit);
        assert_eq!(out, "line");
    }

    #[test]
    fn stop_prefix_that_does_not_complete_is_eventually_emitted() {
        // "E" looked like the start of "END" but turned out to be "Every" — it must still be
        // delivered, exactly once, in order.
        let (out, hit) = run_stops(&["END"], &["E", "very", " day"]);
        assert!(!hit);
        assert_eq!(out, "Every day");
    }

    #[test]
    fn held_prefix_is_flushed_at_end_of_generation() {
        // Generation ends while the matcher still holds a partial prefix -> flush must emit it.
        let (out, hit) = run_stops(&["END"], &["done E"]);
        assert!(!hit);
        assert_eq!(out, "done E");
    }

    #[test]
    fn multiple_stops_take_the_earliest_match() {
        let (out, hit) = run_stops(&["World", "lo"], &["hel", "lo World"]);
        assert!(hit);
        assert_eq!(out, "hel");
    }

    #[test]
    fn no_stops_is_a_passthrough() {
        let (out, hit) = run_stops(&[], &["a", "b", "c"]);
        assert!(!hit);
        assert_eq!(out, "abc");
        assert!(!StopMatcher::new(vec![]).is_active());
    }

    #[test]
    fn multibyte_stop_split_mid_codepoint_is_safe() {
        // Pieces are always whole UTF-8, but a stop's own bytes may straddle them: "→END" arriving
        // as "→" + "END". Must fire without panicking on a char boundary.
        let (out, hit) = run_stops(&["→END"], &["x", "→", "END", "y"]);
        assert!(hit);
        assert_eq!(out, "x");
    }

    #[test]
    fn nothing_is_emitted_after_a_hit() {
        let mut m = StopMatcher::new(vec!["END".into()]);
        assert_eq!(m.push("aEND"), "a");
        assert!(m.hit());
        assert_eq!(m.push("more"), "");
        assert_eq!(m.flush(), "");
    }

    // --- finish_reason ------------------------------------------------------

    #[test]
    fn finish_reason_strings() {
        assert_eq!(Finish::Stop.as_str(), "stop");
        assert_eq!(Finish::Length.as_str(), "length");
        assert_eq!(Finish::ToolCalls.as_str(), "tool_calls");
    }

    // --- flatten_content unit tests ----------------------------------------

    #[test]
    fn flatten_content_string_value() {
        let v = Some(serde_json::Value::String("hello world".into()));
        assert_eq!(flatten_content("user", &v).unwrap(), "hello world");
    }

    #[test]
    fn flatten_content_array_joins_text_and_refusal_parts() {
        let v = Some(serde_json::json!([
            {"type": "text",    "text": "hello"},
            {"type": "refusal", "refusal": " world"}
        ]));
        assert_eq!(flatten_content("assistant", &v).unwrap(), "hello world");
        // `refusal` is an assistant-only part.
        let e = flatten_content("user", &v).unwrap_err();
        assert_eq!(e.param, "messages");
        assert!(e.message.contains("refusal"), "{}", e.message);
    }

    #[test]
    fn flatten_content_refuses_a_part_that_is_not_text() {
        for kind in ["image_url", "input_audio", "file", "video"] {
            let v = Some(serde_json::json!([
                {"type": "text", "text": "hello"},
                {"type": kind, kind: {}}
            ]));
            let e = flatten_content("user", &v).unwrap_err();
            assert_eq!(e.param, "messages");
            assert!(e.message.contains(kind), "{}", e.message);
            assert!(e.message.contains("not supported yet"), "{}", e.message);
        }
        for bad in [
            serde_json::json!(["bare string"]),
            serde_json::json!([{"text": "no type"}]),
            serde_json::json!([{"type": "text"}]),
            serde_json::json!([{"type": "text", "text": 1}]),
        ] {
            assert_eq!(
                flatten_content("user", &Some(bad)).unwrap_err().param,
                "messages"
            );
        }
    }

    #[test]
    fn flatten_content_none_gives_empty_string() {
        assert_eq!(flatten_content("user", &None).unwrap(), "");
    }

    #[test]
    fn flatten_content_null_json_gives_empty_string() {
        // An assistant tool-call message legally has `content: null` — it must flatten to "" (not the
        // literal "null", which would inject a stray word into the prompt).
        assert_eq!(
            flatten_content("user", &Some(serde_json::Value::Null)).unwrap(),
            ""
        );
    }

    /// OpenAI's `content` is a string, an array of parts or null. Any other JSON type is refused
    /// naming its type, never pasted into the prompt as JSON text; JSON text inside a string is
    /// ordinary content.
    #[test]
    fn flatten_content_refuses_a_content_that_is_not_string_array_or_null() {
        use serde_json::json;
        for (v, kind) in [
            (json!(42), "number"),
            (json!(-1.5), "number"),
            (json!(true), "boolean"),
            (json!(false), "boolean"),
            (json!({"a": 1}), "object"),
        ] {
            let e = flatten_content("user", &Some(v)).unwrap_err();
            assert_eq!(e.param, "messages");
            assert!(e.message.contains(kind), "{}", e.message);
            assert!(e.message.contains("not supported yet"), "{}", e.message);
        }
        assert_eq!(
            flatten_content("user", &Some(json!(r#"{"a":1}"#))).unwrap(),
            r#"{"a":1}"#
        );
    }

    /// Over HTTP, on both the unary and the streaming path: an image part and a numeric content
    /// are a `400` naming `messages`, before any generator work; a replayed assistant turn with
    /// `content: null` and `tool_calls` still gets its reply.
    #[tokio::test]
    async fn unsupported_message_content_is_a_400_naming_messages() {
        let gen: Arc<dyn ChatGenerator> = Arc::new(VocabCountingGen(Arc::new(AtomicU64::new(0))));
        let image = r#"[{"type":"text","text":"what is this"},
            {"type":"image_url","image_url":{"url":"data:image/png;base64,AA=="}}]"#;
        for content in [image, "42", "true", r#"{"a":1}"#] {
            for stream in ["false", "true"] {
                let body = format!(
                    r#"{{"model":"m","stream":{stream},"messages":[{{"role":"user","content":{content}}}]}}"#
                );
                let resp = post_chat(router_for(gen.clone()), &body).await;
                assert_eq!(resp.status(), StatusCode::BAD_REQUEST, "{body}");
                let v = body_json(resp).await;
                assert_eq!(v["error"]["param"], "messages", "{body}");
                assert_eq!(v["error"]["type"], "invalid_request_error", "{body}");
                let msg = v["error"]["message"].as_str().unwrap();
                assert!(msg.contains("not supported yet"), "{msg}");
            }
        }
        let body = r#"{"model":"m","messages":[
            {"role":"user","content":"list"},
            {"role":"assistant","content":null,"tool_calls":[
                {"id":"a1","type":"function","function":{"name":"ls","arguments":"{}"}}]},
            {"role":"tool","tool_call_id":"a1","content":"x"}]}"#;
        let resp = post_chat(router_for(gen), body).await;
        assert_eq!(resp.status(), StatusCode::OK);
    }

    /// An empty `messages` array is refused with a `400` naming `messages` on both unary and
    /// streaming requests, without breaking earlier sampling-parameter validation.
    #[tokio::test]
    async fn empty_messages_is_a_400_naming_messages() {
        let g: Arc<dyn ChatGenerator> = Arc::new(EchoGen("alpha"));
        for stream in [false, true] {
            let body = format!(r#"{{"model":"m","stream":{stream},"messages":[]}}"#);
            let resp = post_chat(router_for(g.clone()), &body).await;
            assert_eq!(resp.status(), StatusCode::BAD_REQUEST, "{body}");
            let v = body_json(resp).await;
            assert_eq!(v["error"]["type"], "invalid_request_error", "{body}");
            assert_eq!(v["error"]["param"], "messages", "{body}");
        }
        // Sampling validation runs first, so an invalid sampling parameter still reports itself.
        let resp = post_chat(
            router_for(g),
            r#"{"model":"m","messages":[],"temperature":-1}"#,
        )
        .await;
        assert_eq!(resp.status(), StatusCode::BAD_REQUEST);
        assert_eq!(body_json(resp).await["error"]["param"], "temperature");
    }

    /// Malformed replayed `tool_calls` (missing `function.name` or non-array shape) are refused
    /// with a `400` naming `messages` instead of silently dropping the call while keeping its
    /// answering `tool` message. `null` and `[]` remain accepted as no tool calls.
    #[tokio::test]
    async fn malformed_replayed_tool_calls_are_a_400_naming_messages() {
        for ok_tc in ["null", "[]"] {
            let raw = format!(r#"{{"role":"assistant","content":null,"tool_calls":{ok_tc}}}"#);
            let msg =
                dto_to_engine(&serde_json::from_str::<ChatMessageDto>(&raw).unwrap()).unwrap();
            assert!(msg.tool_calls.is_none(), "{raw}");
        }

        let g: Arc<dyn ChatGenerator> = Arc::new(EchoGen("alpha"));
        for bad_tc in [
            r#"[{"id":"a1","type":"function","function":{"arguments":"{}"}}]"#,
            r#"[{"id":"a1","type":"function","function":{"name":"","arguments":"{}"}}]"#,
            r#"[{"id":"a1","type":"function","function":{"name":42,"arguments":"{}"}}]"#,
            r#"[{"id":"a1","type":"function"}]"#,
            r#""not-an-array""#,
        ] {
            let dto_raw = format!(r#"{{"role":"assistant","content":null,"tool_calls":{bad_tc}}}"#);
            let err = dto_to_engine(&serde_json::from_str::<ChatMessageDto>(&dto_raw).unwrap())
                .unwrap_err();
            assert_eq!(err.param, "messages", "{bad_tc}");

            let body = format!(
                r#"{{"model":"m","messages":[
                    {{"role":"user","content":"list"}},
                    {{"role":"assistant","content":null,"tool_calls":{bad_tc}}},
                    {{"role":"tool","tool_call_id":"a1","content":"x"}}]}}"#
            );
            let resp = post_chat(router_for(g.clone()), &body).await;
            assert_eq!(resp.status(), StatusCode::BAD_REQUEST, "{bad_tc}");
            let v = body_json(resp).await;
            assert_eq!(v["error"]["type"], "invalid_request_error", "{bad_tc}");
            assert_eq!(v["error"]["param"], "messages", "{bad_tc}");
        }
    }

    // --- make_id uniqueness (audit finding 4) ------------------------------

    #[test]
    fn make_id_is_unique_across_rapid_calls() {
        // Two completions minted in the same millisecond (routine under --parallel N) must NOT
        // collide — the monotonic suffix guarantees it even when the ms component is identical.
        let n = 10_000;
        let ids: std::collections::HashSet<String> = (0..n).map(|_| make_id()).collect();
        assert_eq!(ids.len(), n, "make_id produced a collision");
    }

    // --- usage totals (audit finding 3) ------------------------------------

    #[test]
    fn usage_total_is_prompt_plus_completion() {
        // The real fix: total == prompt + completion, from real counts, not content.len()/4.
        let outcome = ChatOutcome {
            finish: Finish::Stop,
            prompt_tokens: 17,
            completion_tokens: 5,
            cached_tokens: 0,
        };
        let usage = UsageInfo::from_outcome(&outcome);
        assert_eq!(usage.total_tokens, 22);
        assert_eq!(
            usage.total_tokens,
            usage.prompt_tokens + usage.completion_tokens
        );
    }

    /// End-to-end: the non-streaming handler must surface the generator's REAL counts (EchoGen
    /// reports 3 prompt + 2 completion), not a byte-length estimate.
    #[tokio::test]
    async fn non_streaming_usage_comes_from_generator() {
        let resp = multi_router()
            .oneshot(
                Request::builder()
                    .method("POST")
                    .uri("/v1/chat/completions")
                    .header("content-type", "application/json")
                    .body(Body::from(
                        r#"{"model":"alpha","messages":[{"role":"user","content":"hi"}]}"#,
                    ))
                    .unwrap(),
            )
            .await
            .unwrap();
        let bytes = resp.into_body().collect().await.unwrap().to_bytes();
        let v: serde_json::Value = serde_json::from_slice(&bytes).unwrap();
        assert_eq!(v["usage"]["prompt_tokens"], 3);
        assert_eq!(v["usage"]["completion_tokens"], 2);
        assert_eq!(v["usage"]["total_tokens"], 5);
    }

    // --- tool_choice parsing (audit finding 6) -----------------------------

    #[test]
    fn tool_choice_string_passes_through() {
        assert_eq!(
            tool_choice_str(&serde_json::json!("required")).unwrap(),
            Some("required".to_string())
        );
        assert_eq!(
            tool_choice_str(&serde_json::json!("auto")).unwrap(),
            Some("auto".to_string())
        );
    }

    /// B22: a forced `tool_choice` the server cannot honour is a 400, not free text.
    ///
    /// `OaiRenderer::tool_constraint` returns `None` as soon as `tools` is absent — without reading
    /// `tool_choice` at all — and `run_chat` treats that as "generate normally". So every case
    /// below used to produce ordinary assistant text while the client believed it had forced a
    /// call.
    #[test]
    fn a_forced_tool_choice_needs_tools_that_can_satisfy_it() {
        let tools = serde_json::json!([{"function": {"name": "bash"}}]);

        // Rejected: nothing to call.
        for choice in ["required", "bash"] {
            assert!(
                validate_tool_choice(Some(choice), None).is_err(),
                "{choice:?} with no tools must 400"
            );
            assert!(
                validate_tool_choice(Some(choice), Some(&serde_json::json!([]))).is_err(),
                "{choice:?} with an empty tools array must 400"
            );
        }
        // Rejected: names no tool that was offered. This is the case that built `{"anyOf": []}`.
        assert!(validate_tool_choice(Some("bogus"), Some(&tools)).is_err());

        // Accepted: policies that are satisfiable without tools, and a name that is present.
        assert!(validate_tool_choice(Some("auto"), None).is_ok());
        assert!(
            validate_tool_choice(Some("none"), None).is_ok(),
            "`none` asks for no tool call, which needs no tools"
        );
        assert!(validate_tool_choice(None, None).is_ok());
        assert!(validate_tool_choice(Some("required"), Some(&tools)).is_ok());
        assert!(validate_tool_choice(Some("bash"), Some(&tools)).is_ok());
    }

    /// The same rule over HTTP, so the wire really returns 400 and names the offending parameter.
    #[tokio::test]
    async fn forced_tool_choice_without_tools_is_a_400() {
        let resp = multi_router()
            .oneshot(
                Request::builder()
                    .method("POST")
                    .uri("/v1/chat/completions")
                    .header("content-type", "application/json")
                    .body(Body::from(
                        r#"{"model":"a","messages":[{"role":"user","content":"hi"}],"tool_choice":"required"}"#,
                    ))
                    .unwrap(),
            )
            .await
            .unwrap();
        assert_eq!(resp.status(), StatusCode::BAD_REQUEST);
        let v = body_json(resp).await;
        assert_eq!(v["error"]["param"], "tool_choice");
        assert_eq!(v["error"]["type"], "invalid_request_error");
    }

    #[test]
    fn tool_choice_named_function_forces_that_tool() {
        let v = serde_json::json!({"type":"function","function":{"name":"bash"}});
        assert_eq!(tool_choice_str(&v).unwrap(), Some("bash".to_string()));
    }

    #[test]
    fn tool_choice_object_without_name_is_an_error_not_auto() {
        // The bug: a forced-tool object lacking function.name silently downgraded to "auto". It must
        // now be a 400 (ParamError), distinguishable from ABSENT (which the caller maps to None).
        let v = serde_json::json!({"type":"function","function":{}});
        let e = tool_choice_str(&v).unwrap_err();
        assert_eq!(e.param, "tool_choice");
        let v = serde_json::json!({"type":"function"});
        assert!(tool_choice_str(&v).is_err());
    }

    #[test]
    fn tool_choice_wrong_shape_is_an_error() {
        assert!(tool_choice_str(&serde_json::json!(42)).is_err());
        assert!(tool_choice_str(&serde_json::json!(["auto"])).is_err());
    }

    #[test]
    fn empty_function_name_is_rejected_in_tools_and_tool_choice() {
        let tools = serde_json::json!([{"type": "function", "function": {"name": ""}}]);
        let err = validate_tools(Some(&tools)).unwrap_err();
        assert_eq!(err.param, "tools");

        let choice = serde_json::json!({"type": "function", "function": {"name": ""}});
        let err = tool_choice_str(&choice).unwrap_err();
        assert_eq!(err.param, "tool_choice");
    }

    #[tokio::test]
    async fn empty_function_name_and_oversized_top_k_return_400() {
        let cases = [
            (
                r#"{"model":"a","messages":[{"role":"user","content":"hi"}],"tools":[{"type":"function","function":{"name":""}}]}"#,
                "tools",
            ),
            (
                r#"{"model":"a","messages":[{"role":"user","content":"hi"}],"tools":[{"type":"function","function":{"name":"bash"}}],"tool_choice":{"type":"function","function":{"name":""}}}"#,
                "tool_choice",
            ),
            (
                r#"{"model":"a","messages":[{"role":"user","content":"hi"}],"top_k":2147483648}"#,
                "top_k",
            ),
        ];
        for (body, expected_param) in cases {
            let resp = multi_router()
                .oneshot(
                    Request::builder()
                        .method("POST")
                        .uri("/v1/chat/completions")
                        .header("content-type", "application/json")
                        .body(Body::from(body))
                        .unwrap(),
                )
                .await
                .unwrap();
            assert_eq!(
                resp.status(),
                StatusCode::BAD_REQUEST,
                "body `{body}` should return 400"
            );
            let v = body_json(resp).await;
            assert_eq!(v["error"]["param"], expected_param);
            assert_eq!(v["error"]["type"], "invalid_request_error");
        }
    }

    #[test]
    fn top_k_accepts_i32_max_and_rejects_above() {
        let ok = GenParams::from_request(&req(r#"{"model":"m","messages":[],"top_k":2147483647}"#))
            .expect("i32::MAX top_k should be accepted");
        assert_eq!(ok.top_k, Some(i32::MAX as usize));

        let err = GenParams::from_request(&req(&format!(
            r#"{{"model":"m","messages":[],"top_k":{}}}"#,
            (i32::MAX as i64) + 1
        )))
        .unwrap_err();
        assert_eq!(err.param, "top_k");
    }

    // --- max_tokens clamp (audit finding 5) --------------------------------

    #[test]
    fn max_tokens_clamps_absurd_values_but_passes_unset_and_normal() {
        // Unset stays unset — the generator keeps applying its own INFR_MAX_NEW default (behaviour
        // unchanged for requests that don't ask for a budget).
        assert_eq!(clamp_max_tokens(None, 1000), None);
        // A sane value under the cap is untouched.
        assert_eq!(clamp_max_tokens(Some(512), 1000), Some(512));
        // An absurd value is capped, not rejected.
        assert_eq!(clamp_max_tokens(Some(10_000_000), 1000), Some(1000));
        // Exactly the cap passes.
        assert_eq!(clamp_max_tokens(Some(1000), 1000), Some(1000));
    }

    // --- optional bearer auth (audit finding 5) ----------------------------

    /// Whether a request carrying `auth_header` passes the gate of a server configured with `keys`.
    fn authorize(keys: &[&str], auth_header: Option<&str>) -> bool {
        keys.is_empty() || matching_key(keys, auth_header).is_some()
    }

    #[test]
    fn auth_disabled_allows_everything() {
        // No key configured => open, regardless of what the client sends.
        assert!(authorize(&[], None));
        assert!(authorize(&[], Some("Bearer whatever")));
        assert!(authorize(&[], Some("garbage")));
    }

    #[test]
    fn auth_enabled_requires_matching_bearer() {
        let key = &["s3cret"];
        // RFC 9110 §11.1: auth schemes are case-insensitive.
        assert!(authorize(key, Some("Bearer s3cret")));
        assert!(authorize(key, Some("bearer s3cret")));
        assert!(authorize(key, Some("BEARER s3cret")));
        assert!(authorize(key, Some("BeArEr s3cret")));
        assert_eq!(matching_key(key, Some("BEARER s3cret")), Some(0));
        assert_eq!(matching_key(key, Some("BeArEr s3cret")), Some(0));
        // Wrong token, missing header, or malformed scheme => denied.
        assert!(!authorize(key, Some("Bearer wrong")));
        assert!(!authorize(key, None));
        assert!(!authorize(key, Some("s3cret")));
        assert!(!authorize(key, Some("Basic s3cret")));
        assert_eq!(matching_key(key, Some("Basic s3cret")), None);
    }

    /// Every listed key is accepted, none of them is mistaken for another, and a token that is
    /// none of them is refused. The answer is the matching key's position, which names its tenant.
    #[test]
    fn auth_accepts_each_listed_key_and_reports_which() {
        let keys = &["alpha", "beta", "gamma"];
        for (i, k) in keys.iter().enumerate() {
            assert_eq!(matching_key(keys, Some(&format!("Bearer {k}"))), Some(i));
        }
        assert_eq!(matching_key(keys, Some("Bearer delta")), None);
        assert_eq!(matching_key(keys, Some("Bearer alph")), None);
        assert_eq!(matching_key(keys, Some("Bearer ")), None);
        assert_eq!(matching_key(keys, None), None);
        // The same key listed twice is one client: its first position.
        assert_eq!(matching_key(&["a", "b", "a"], Some("Bearer a")), Some(0));
    }

    /// The constant-time swap is a comparison, not a hash or a prefix check — so pin the two
    /// mistakes a hand-rolled "no early exit" loop typically makes.
    ///
    /// 1. SAME-LENGTH tokens must still be decided on CONTENT. A fold that ORs XORs together is
    ///    easy to get wrong in the direction of always-equal (e.g. accumulating `&=`, or seeding
    ///    the accumulator with the wrong identity), and same-length pairs are the only case where
    ///    that bug is invisible to the length check.
    /// 2. A correct PREFIX must be rejected. `ct_eq` answers `false` on a length mismatch, but a
    ///    zip-based loop silently compares only `min(len)` bytes and would accept `"s3c"` for
    ///    `"s3cret"` — the exact shape an attacker walks a key out with.
    #[test]
    fn auth_compares_full_token_not_a_prefix() {
        let key = &["s3cret"];
        // Same length as the wrong token below, and correct => allowed.
        assert!(authorize(key, Some("Bearer s3cret")));
        // Same length, differs only in the LAST byte => denied.
        assert!(!authorize(key, Some("Bearer s3creT")));
        // Same length, differs only in the FIRST byte => denied.
        assert!(!authorize(key, Some("Bearer S3cret")));
        // Correct prefix, short => denied (never "equal so far, therefore equal").
        assert!(!authorize(key, Some("Bearer s3c")));
        assert!(!authorize(key, Some("Bearer s")));
        assert!(!authorize(key, Some("Bearer ")));
        // Correct prefix, long => denied.
        assert!(!authorize(key, Some("Bearer s3cretx")));
        // The header's `str::trim` still runs before the compare (surrounding whitespace is not
        // part of the token), so a padded correct token is accepted and a padded wrong one is not.
        assert!(authorize(key, Some("Bearer   s3cret  ")));
        assert!(!authorize(key, Some("Bearer   s3cre  ")));
    }

    // --- the `serve.*` knobs, driven through a `Config` (R7: never the environment) ------

    /// `serve.api_keys` decides whether auth is on, and empty entries still mean OFF — the grammar
    /// `INFR_API_KEYS=` has always had. Getting this backwards would turn an empty key into a
    /// credential every request has to guess, so it is asserted explicitly.
    #[test]
    fn configured_api_keys_read_the_config_and_empty_still_means_no_auth() {
        let mut cfg = Config::default();
        assert!(
            configured_api_keys(&cfg).is_empty(),
            "unset => auth disabled"
        );

        cfg.serve.api_keys = Some(vec![]);
        assert!(
            configured_api_keys(&cfg).is_empty(),
            "empty list => auth DISABLED"
        );

        cfg.serve.api_keys = Some(vec![String::new()]);
        assert!(
            configured_api_keys(&cfg).is_empty(),
            "empty key => auth DISABLED"
        );

        cfg.serve.api_keys = Some(vec!["hunter2".into(), String::new(), "swordfish".into()]);
        assert_eq!(configured_api_keys(&cfg), ["hunter2", "swordfish"]);
        // …and a configured key really does gate the request, and an empty token matches none.
        let keys = configured_api_keys(&cfg);
        assert!(authorize(&keys, Some("Bearer hunter2")));
        assert!(authorize(&keys, Some("Bearer swordfish")));
        assert!(!authorize(&keys, None));
        assert!(!authorize(&keys, Some("Bearer ")));
    }

    /// `serve.max_tokens_cap` feeds the clamp, and a non-positive value falls back to the shipped
    /// default rather than clamping every request to zero.
    #[test]
    fn max_tokens_cap_reads_the_config_and_rejects_non_positive() {
        let mut cfg = Config::default();
        assert_eq!(max_tokens_cap(&cfg), DEFAULT_MAX_TOKENS_CAP);

        cfg.serve.max_tokens_cap = 4096;
        assert_eq!(max_tokens_cap(&cfg), 4096);
        assert_eq!(
            clamp_max_tokens(Some(10_000), max_tokens_cap(&cfg)),
            Some(4096)
        );

        cfg.serve.max_tokens_cap = 0;
        assert_eq!(max_tokens_cap(&cfg), DEFAULT_MAX_TOKENS_CAP);
    }

    /// End to end through the router: a state built with `serve.api_keys` set answers 401 without a
    /// bearer token and gets past auth with one. Proves the handler reads the state's config, not
    /// the process environment.
    #[tokio::test]
    async fn configured_api_keys_gate_the_chat_endpoint() {
        let mut cfg = Config::default();
        cfg.serve.api_keys = Some(vec!["s3cret".into()]);
        let state = AppState::headless("test-model", Arc::new(cfg));
        let body = r#"{"model":"test-model","messages":[{"role":"user","content":"hi"}]}"#;
        let req = |auth: Option<&str>| {
            let mut b = Request::builder()
                .method("POST")
                .uri("/v1/chat/completions")
                .header("content-type", "application/json");
            if let Some(a) = auth {
                b = b.header("authorization", a);
            }
            b.body(Body::from(body)).unwrap()
        };
        let resp = build_router(state.clone())
            .oneshot(req(None))
            .await
            .unwrap();
        assert_eq!(resp.status(), StatusCode::UNAUTHORIZED);
        // With the right token the request gets PAST auth (headless => 500 from the missing
        // engine, which is exactly "not 401").
        let resp = build_router(state)
            .oneshot(req(Some("Bearer s3cret")))
            .await
            .unwrap();
        assert_ne!(resp.status(), StatusCode::UNAUTHORIZED);
    }

    /// `/v1/models` enumerates what the process is hosting, so a configured key must gate it too —
    /// otherwise anyone who can reach the port learns every model id for free, on a server whose
    /// operator explicitly said it is not open. `/health` must stay OPEN through the same config: a
    /// load balancer holds no bearer token, and a bare 200 discloses nothing.
    #[tokio::test]
    async fn configured_api_keys_gate_models_but_never_health() {
        let mut cfg = Config::default();
        cfg.serve.api_keys = Some(vec!["s3cret".into()]);
        let state = AppState::headless("test-model", Arc::new(cfg));
        let get = |uri: &str, auth: Option<&str>| {
            let mut b = Request::builder().uri(uri);
            if let Some(a) = auth {
                b = b.header("authorization", a);
            }
            b.body(Body::empty()).unwrap()
        };

        // No bearer => 401, in the same envelope the chat handler returns.
        let resp = build_router(state.clone())
            .oneshot(get("/v1/models", None))
            .await
            .unwrap();
        assert_eq!(resp.status(), StatusCode::UNAUTHORIZED);
        let bytes = resp.into_body().collect().await.unwrap().to_bytes();
        let v: serde_json::Value = serde_json::from_slice(&bytes).unwrap();
        assert_eq!(v["error"]["type"], "invalid_request_error");
        assert_eq!(v["error"]["code"], "invalid_api_key");
        assert_eq!(
            v["error"]["message"],
            "missing or invalid Authorization bearer token"
        );
        // …and the model list did NOT leak into the error body.
        assert!(
            !String::from_utf8_lossy(&bytes).contains("test-model"),
            "a 401 must not disclose the model set: {bytes:?}"
        );

        // Wrong bearer => still 401.
        let resp = build_router(state.clone())
            .oneshot(get("/v1/models", Some("Bearer wrong")))
            .await
            .unwrap();
        assert_eq!(resp.status(), StatusCode::UNAUTHORIZED);

        // Right bearer => the unchanged 200 body.
        let resp = build_router(state.clone())
            .oneshot(get("/v1/models", Some("Bearer s3cret")))
            .await
            .unwrap();
        assert_eq!(resp.status(), StatusCode::OK);
        let bytes = resp.into_body().collect().await.unwrap().to_bytes();
        let v: serde_json::Value = serde_json::from_slice(&bytes).unwrap();
        assert_eq!(v["object"], "list");
        assert_eq!(v["data"][0]["id"], "test-model");
        assert_eq!(v["data"][0]["object"], "model");
        assert_eq!(v["data"][0]["owned_by"], "local");

        // /health is open both ways.
        for auth in [None, Some("Bearer s3cret")] {
            let resp = build_router(state.clone())
                .oneshot(get("/health", auth))
                .await
                .unwrap();
            assert_eq!(resp.status(), StatusCode::OK, "auth={auth:?}");
        }
    }

    // --- per-request wall-clock deadline ------------------------------------

    /// `serve.request_timeout_secs` is OFF (unbounded) by default, and `0` explicitly means the
    /// same thing — a deadline truncates legitimate long replies, so it is opt-in only.
    #[test]
    fn request_timeout_is_off_by_default_and_zero_means_unbounded() {
        let mut cfg = Config::default();
        assert_eq!(request_timeout(&cfg), None, "default => no deadline");

        cfg.serve.request_timeout_secs = 0;
        assert_eq!(request_timeout(&cfg), None, "0 => no deadline");

        cfg.serve.request_timeout_secs = 300;
        assert_eq!(request_timeout(&cfg), Some(Duration::from_secs(300)));

        // An absurd duration that overflows `Instant::checked_add` must not panic; treat as unbounded.
        assert!(RequestDeadline::arm(Duration::from_secs(u64::MAX)).is_none());
    }

    /// A generator that never stops on its own: it emits one delta and then polls `cancel` until
    /// something latches it — exactly the shape of a real decode loop, and the only way to test
    /// that the deadline reaches the abort mechanism rather than just abandoning the join. Returns
    /// `Finish::Stop`, because that is what a real generator reports when it is aborted: it cannot
    /// tell WHY the flag was set, which is why the handler has to relabel.
    struct LoopGen;
    impl ChatGenerator for LoopGen {
        fn status(&self) -> GeneratorStatus {
            cpu_status()
        }

        fn vocab_size(&self) -> usize {
            TEST_VOCAB
        }

        fn chat(
            &self,
            _messages: &[ChatMessage],
            _tools: Option<&serde_json::Value>,
            _tool_choice: Option<&str>,
            _params: &GenParams,
            cancel: &Arc<AtomicBool>,
            on_delta: &mut dyn FnMut(Delta),
        ) -> anyhow::Result<ChatOutcome> {
            on_delta(Delta::Content("partial".into()));
            while !cancel.load(Ordering::Relaxed) {
                std::thread::sleep(Duration::from_millis(2));
            }
            Ok(ChatOutcome {
                finish: Finish::Stop,
                prompt_tokens: 3,
                completion_tokens: 1,
                cached_tokens: 0,
            })
        }
    }

    /// One entry hosting `gen`, routed as `"m"` — the handler-level fixture the deadline tests
    /// need, since `non_streaming`/`streaming` take a `ModelEntry` and a deadline directly (the
    /// knob is in whole SECONDS, so driving these through the router could not stay sub-second).
    fn deadline_entry(generator: Arc<dyn ChatGenerator>) -> ModelEntry {
        AppState::new(generator, "m", 1, Arc::new(Config::default())).route("m")
    }

    /// The per-request context the two generation paths take, with a fresh (undrained) stats sink —
    /// the handler builds this from the request; a test that calls `streaming`/`non_streaming`
    /// directly has to build its own.
    fn test_ctx(deadline: Option<Duration>, stream: bool) -> ReqCtx {
        ReqCtx {
            id: next_req_id(),
            cid: "cid".into(),
            model_id: "m".into(),
            created: 0,
            deadline: deadline.and_then(RequestDeadline::arm),
            keep_alive: None,
            stream,
            include_usage: false,
            stats: Arc::default(),
            activity: Arc::new(idle::Activity::default()).enter().unwrap(),
        }
    }

    fn user_msg() -> Vec<ChatMessage> {
        vec![ChatMessage {
            role: "user".into(),
            content: "hi".into(),
            tool_calls: None,
            tool_call_id: None,
            name: None,
        }]
    }

    async fn body_json(resp: Response) -> serde_json::Value {
        let bytes = resp.into_body().collect().await.unwrap().to_bytes();
        serde_json::from_slice(&bytes).unwrap()
    }

    /// The non-streaming deadline: it fires, the client still gets what was generated, and the
    /// finish reason is `length` — NOT a 500, and not the `stop` the generator itself reported.
    #[tokio::test]
    async fn non_streaming_deadline_returns_partial_content_as_length() {
        let started = std::time::Instant::now();
        let resp = non_streaming(
            deadline_entry(Arc::new(LoopGen)),
            None,
            user_msg(),
            None,
            None,
            GenParams::default(),
            test_ctx(Some(Duration::from_millis(150)), false),
        )
        .await;
        assert_eq!(resp.status(), StatusCode::OK, "a deadline is not a failure");
        let v = body_json(resp).await;
        assert_eq!(v["choices"][0]["finish_reason"], "length");
        assert_eq!(
            v["choices"][0]["message"]["content"], "partial",
            "the partial completion must survive the deadline"
        );
        // The handler kept awaiting the join after latching the abort, so by the time it answered
        // the blocking task had really ended — and with it, its slot permit.
        assert!(
            started.elapsed() < Duration::from_secs(5),
            "the deadline did not stop the generator"
        );
    }

    /// The permit is genuinely back: the entry admits `--parallel 1` at a time, so a SECOND request
    /// on the same entry can only be served if the first one's blocking task actually ended. If the
    /// deadline had merely timed out the join and left the task running, this would hang.
    #[tokio::test]
    async fn deadline_frees_the_slot_for_the_next_request() {
        let entry = deadline_entry(Arc::new(LoopGen));
        for _ in 0..2 {
            let resp = non_streaming(
                entry.clone(),
                None,
                user_msg(),
                None,
                None,
                GenParams::default(),
                test_ctx(Some(Duration::from_millis(100)), false),
            )
            .await;
            assert_eq!(
                body_json(resp).await["choices"][0]["finish_reason"],
                "length"
            );
        }
        assert_eq!(
            entry.slots.available_permits(),
            1,
            "the slot must be back after a deadline hit"
        );
    }

    /// A request that finishes well inside its deadline is untouched: real content, the
    /// generator's OWN finish reason, and no relabelling.
    #[tokio::test]
    async fn generation_inside_the_deadline_is_untouched() {
        let resp = non_streaming(
            deadline_entry(Arc::new(EchoGen("alpha"))),
            None,
            user_msg(),
            None,
            None,
            GenParams::default(),
            test_ctx(Some(Duration::from_secs(30)), false),
        )
        .await;
        let v = body_json(resp).await;
        assert_eq!(v["choices"][0]["finish_reason"], "stop");
        assert_eq!(v["choices"][0]["message"]["content"], "from:alpha");
    }

    /// The streaming deadline: the deltas already sent are kept, the finish chunk says `length`,
    /// and `[DONE]` still closes the stream.
    #[tokio::test]
    async fn streaming_deadline_finishes_with_length() {
        let resp = streaming(
            deadline_entry(Arc::new(LoopGen)),
            None,
            user_msg(),
            None,
            None,
            GenParams::default(),
            test_ctx(Some(Duration::from_millis(150)), true),
        )
        .await;
        assert_eq!(resp.status(), StatusCode::OK);
        let bytes = resp.into_body().collect().await.unwrap().to_bytes();
        let text = String::from_utf8(bytes.to_vec()).unwrap();
        assert!(text.contains("partial"), "partial content lost: {text}");
        assert!(
            text.contains("\"finish_reason\":\"length\""),
            "a deadline hit must finish as `length`: {text}"
        );
        assert!(
            !text.contains("\"finish_reason\":\"stop\""),
            "the generator's `stop` must not reach the wire: {text}"
        );
        assert!(text.contains("[DONE]"), "sentinel missing: {text}");
    }

    /// The watchdog must not outlive its request. Dropping the "generation finished" sender — which
    /// is what the blocking task does when it returns, or unwinds — has to end the timer task, or a
    /// long-lived server accumulates one sleeping task per request. Asserted by waiting PAST the
    /// deadline and finding the flags still clear.
    #[tokio::test]
    async fn dropping_the_done_signal_disarms_the_watchdog() {
        /// How long the watchdog under test waits before it fires.
        const WATCHDOG_DEADLINE: Duration = Duration::from_millis(50);
        /// How long the test sleeps after arming a watchdog before reading its flags; a multiple of
        /// the deadline so a watchdog left armed has time to fire.
        const WATCHDOG_WAIT: Duration = WATCHDOG_DEADLINE.saturating_mul(4);
        /// The most the test gives an armed watchdog to latch its flags, however loaded the host.
        const WATCHDOG_LATCH_LIMIT: Duration = Duration::from_secs(5);

        let cancel = Arc::new(AtomicBool::new(false));
        let hit = Arc::new(AtomicBool::new(false));
        let done_tx = arm_deadline(WATCHDOG_DEADLINE, cancel.clone(), hit.clone());
        drop(done_tx); // the generation finished first
        tokio::time::sleep(WATCHDOG_WAIT).await;
        // Let a watchdog that was wrongly left armed run, as in the second half.
        tokio::task::yield_now().await;
        assert!(
            !cancel.load(Ordering::Relaxed) && !hit.load(Ordering::Relaxed),
            "a disarmed watchdog must never fire (cancel={}, hit={})",
            cancel.load(Ordering::Relaxed),
            hit.load(Ordering::Relaxed)
        );

        // …and one that is NOT disarmed does fire, on both flags (so the finish reason can tell a
        // deadline apart from a client disconnect, which latches only `cancel`). The flags are
        // polled rather than read once: the runtime can fire the test's timer and the watchdog's in
        // the same park and poll the test body first, before the watchdog has stored anything.
        let cancel = Arc::new(AtomicBool::new(false));
        let hit = Arc::new(AtomicBool::new(false));
        let _done_tx = arm_deadline(WATCHDOG_DEADLINE, cancel.clone(), hit.clone());
        tokio::time::sleep(WATCHDOG_WAIT).await;
        let give_up = tokio::time::Instant::now() + WATCHDOG_LATCH_LIMIT;
        while !(cancel.load(Ordering::Relaxed) && hit.load(Ordering::Relaxed))
            && tokio::time::Instant::now() < give_up
        {
            tokio::task::yield_now().await;
        }
        assert!(
            cancel.load(Ordering::Relaxed) && hit.load(Ordering::Relaxed),
            "an armed watchdog must latch both flags (cancel={}, hit={})",
            cancel.load(Ordering::Relaxed),
            hit.load(Ordering::Relaxed)
        );
    }

    /// A request queued behind an occupied slot times out once `request_timeout_secs` expires
    /// instead of waiting indefinitely, returning `504 Gateway Timeout`, folding a failure, and
    /// leaving the `queued`/`active` gauges at zero — on both unary and streaming paths.
    #[tokio::test]
    async fn queued_request_times_out_while_waiting_for_a_slot() {
        let entry = deadline_entry(Arc::new(EchoGen("alpha")));
        let _held = entry.slots.clone().acquire_owned().await.unwrap();

        for stream in [false, true] {
            let stats: Arc<ServeStats> = Arc::default();
            let ctx = ReqCtx {
                stats: stats.clone(),
                ..test_ctx(Some(Duration::from_millis(50)), stream)
            };
            let fut = async {
                if stream {
                    streaming(
                        entry.clone(),
                        None,
                        user_msg(),
                        None,
                        None,
                        GenParams::default(),
                        ctx,
                    )
                    .await
                } else {
                    non_streaming(
                        entry.clone(),
                        None,
                        user_msg(),
                        None,
                        None,
                        GenParams::default(),
                        ctx,
                    )
                    .await
                }
            };
            let resp = tokio::time::timeout(Duration::from_secs(2), fut)
                .await
                .expect("queued request must time out instead of waiting forever");
            assert_eq!(
                resp.status(),
                StatusCode::GATEWAY_TIMEOUT,
                "stream={stream}"
            );
            let v = body_json(resp).await;
            assert_eq!(v["error"]["type"], "server_error", "stream={stream}");
            assert_eq!(stats.queued.load(Ordering::Relaxed), 0);
            assert_eq!(stats.active.load(Ordering::Relaxed), 0);
            let win = stats.drain(Duration::from_secs(1));
            assert_eq!((win.completed, win.failed), (1, 1), "stream={stream}");
        }
    }

    /// Waiting to prepare shares the same per-request deadline: a request stuck behind an occupied
    /// preparation permit returns `504 Gateway Timeout` and folds a failure.
    #[tokio::test]
    async fn queued_request_times_out_while_waiting_to_prepare() {
        let entry = deadline_entry(Arc::new(EchoGen("alpha")));
        let _held = entry.prepares.clone().acquire_owned().await.unwrap();
        let stats: Arc<ServeStats> = Arc::default();
        let ctx = ReqCtx {
            stats: stats.clone(),
            ..test_ctx(Some(Duration::from_millis(50)), false)
        };
        let res = tokio::time::timeout(
            Duration::from_secs(2),
            prepare_bounded(&entry, &ctx, || 42usize),
        )
        .await
        .expect("prepare wait must respect the deadline");
        let resp = *res.unwrap_err();
        assert_eq!(resp.status(), StatusCode::GATEWAY_TIMEOUT);
        let win = stats.drain(Duration::from_secs(1));
        assert_eq!((win.completed, win.failed), (1, 1));
    }

    /// Time spent queued for a slot counts against the generation deadline: holding the slot for
    /// 350 ms of a 700 ms deadline leaves only ~350 ms for generation, never a fresh 700 ms.
    #[tokio::test]
    async fn queue_wait_counts_against_the_generation_deadline() {
        struct TimedLoopGen(Arc<std::sync::Mutex<Option<Duration>>>);
        impl ChatGenerator for TimedLoopGen {
            fn status(&self) -> GeneratorStatus {
                cpu_status()
            }
            fn vocab_size(&self) -> usize {
                TEST_VOCAB
            }
            fn chat(
                &self,
                _: &[ChatMessage],
                _: Option<&serde_json::Value>,
                _: Option<&str>,
                _: &GenParams,
                cancel: &Arc<AtomicBool>,
                on_delta: &mut dyn FnMut(Delta),
            ) -> anyhow::Result<ChatOutcome> {
                let start = Instant::now();
                on_delta(Delta::Content("partial".into()));
                while !cancel.load(Ordering::Relaxed) {
                    std::thread::sleep(Duration::from_millis(2));
                }
                *self.0.lock().unwrap() = Some(start.elapsed());
                Ok(ChatOutcome {
                    finish: Finish::Stop,
                    prompt_tokens: 3,
                    completion_tokens: 1,
                    cached_tokens: 0,
                })
            }
        }

        for stream in [false, true] {
            let gen_dur = Arc::new(std::sync::Mutex::new(None));
            let entry = deadline_entry(Arc::new(TimedLoopGen(gen_dur.clone())));
            let held = entry.slots.clone().acquire_owned().await.unwrap();
            let releaser = tokio::spawn(async move {
                tokio::time::sleep(Duration::from_millis(350)).await;
                drop(held);
            });
            let ctx = test_ctx(Some(Duration::from_millis(700)), stream);
            let resp = if stream {
                streaming(
                    entry,
                    None,
                    user_msg(),
                    None,
                    None,
                    GenParams::default(),
                    ctx,
                )
                .await
            } else {
                non_streaming(
                    entry,
                    None,
                    user_msg(),
                    None,
                    None,
                    GenParams::default(),
                    ctx,
                )
                .await
            };
            releaser.await.unwrap();
            assert_eq!(resp.status(), StatusCode::OK, "stream={stream}");
            let bytes = resp.into_body().collect().await.unwrap().to_bytes();
            let text = String::from_utf8(bytes.to_vec()).unwrap();
            assert!(
                text.contains("\"finish_reason\":\"length\""),
                "stream={stream}: {text}"
            );
            let ran_for = gen_dur.lock().unwrap().expect("generation ran");
            assert!(
                ran_for < Duration::from_millis(550),
                "stream={stream}: generation ran for {ran_for:?}, expected queue wait to be deducted from 700 ms budget"
            );
        }
    }

    // --- finish-reason mapping: Err is an error frame, never `stop` (finding 1) ---

    /// A generator whose `chat` fails mid-stream. The streaming path must NOT relabel this as a
    /// clean `stop`; it must emit a terminal error frame, then `[DONE]`.
    struct FailGen;
    impl ChatGenerator for FailGen {
        fn status(&self) -> GeneratorStatus {
            cpu_status()
        }

        fn vocab_size(&self) -> usize {
            TEST_VOCAB
        }

        fn chat(
            &self,
            _messages: &[ChatMessage],
            _tools: Option<&serde_json::Value>,
            _tool_choice: Option<&str>,
            _params: &GenParams,
            _cancel: &Arc<AtomicBool>,
            on_delta: &mut dyn FnMut(Delta),
        ) -> anyhow::Result<ChatOutcome> {
            on_delta(Delta::Content("partial".into()));
            anyhow::bail!("boom mid-stream")
        }
    }

    #[tokio::test]
    async fn streaming_error_emits_error_frame_not_stop() {
        let g: Arc<dyn ChatGenerator> = Arc::new(FailGen);
        let router = build_router(AppState::new(g, "m", 1, Arc::new(Config::default())));
        let resp = router
            .oneshot(
                Request::builder()
                    .method("POST")
                    .uri("/v1/chat/completions")
                    .header("content-type", "application/json")
                    .body(Body::from(
                        r#"{"model":"m","messages":[{"role":"user","content":"hi"}],"stream":true}"#,
                    ))
                    .unwrap(),
            )
            .await
            .unwrap();
        assert_eq!(resp.status(), StatusCode::OK);
        let bytes = resp.into_body().collect().await.unwrap().to_bytes();
        let text = String::from_utf8(bytes.to_vec()).unwrap();
        // A terminal error frame is present, the stream is closed with [DONE], and NO finish chunk
        // ever claimed a clean "stop".
        assert!(text.contains("\"error\""), "missing error frame: {text}");
        assert!(
            text.contains("boom mid-stream"),
            "error message lost: {text}"
        );
        assert!(text.contains("[DONE]"), "sentinel missing: {text}");
        assert!(
            !text.contains("\"finish_reason\":\"stop\""),
            "an Err must not report a clean stop: {text}"
        );
    }

    /// A generator that refuses every request with a [`ParamError`], as a backend that cannot
    /// apply a sampling field does.
    struct RefusingGen;
    impl ChatGenerator for RefusingGen {
        fn status(&self) -> GeneratorStatus {
            cpu_status()
        }

        fn vocab_size(&self) -> usize {
            TEST_VOCAB
        }

        fn chat(
            &self,
            _messages: &[ChatMessage],
            _tools: Option<&serde_json::Value>,
            _tool_choice: Option<&str>,
            _params: &GenParams,
            _cancel: &Arc<AtomicBool>,
            _on_delta: &mut dyn FnMut(Delta),
        ) -> anyhow::Result<ChatOutcome> {
            Err(ParamError {
                param: "min_p",
                message: "min_p is not supported by the test backend".into(),
            }
            .into())
        }
    }

    /// A generator's [`ParamError`] is the request's fault: a 400 naming the field, and when
    /// streaming a terminal error frame carrying the same, not a 500 or an anonymous failure.
    #[tokio::test]
    async fn a_generator_param_error_is_a_400_naming_the_field() {
        let gen: Arc<dyn ChatGenerator> = Arc::new(RefusingGen);
        let base = r#""model":"m","messages":[{"role":"user","content":"hi"}]"#;
        let resp = post_chat(router_for(gen.clone()), &format!("{{{base}}}")).await;
        assert_eq!(resp.status(), StatusCode::BAD_REQUEST);
        let bytes = resp.into_body().collect().await.unwrap().to_bytes();
        let v: serde_json::Value = serde_json::from_slice(&bytes).unwrap();
        assert_eq!(v["error"]["type"], "invalid_request_error");
        assert_eq!(v["error"]["param"], "min_p");
        let resp = post_chat(router_for(gen), &format!(r#"{{{base},"stream":true}}"#)).await;
        let bytes = resp.into_body().collect().await.unwrap().to_bytes();
        let text = String::from_utf8(bytes.to_vec()).unwrap();
        assert!(text.contains(r#""param":"min_p""#), "{text}");
        assert!(text.contains("invalid_request_error"), "{text}");
    }

    /// A generator whose `chat` PANICS mid-stream, which is not the same as returning `Err`: the
    /// unwind skips every arm of the `match res` below it, so before B23 the only thing that ran
    /// was `DoneGuard`'s `[DONE]`.
    struct PanicGen;
    impl ChatGenerator for PanicGen {
        fn status(&self) -> GeneratorStatus {
            cpu_status()
        }

        fn vocab_size(&self) -> usize {
            TEST_VOCAB
        }

        fn chat(
            &self,
            _messages: &[ChatMessage],
            _tools: Option<&serde_json::Value>,
            _tool_choice: Option<&str>,
            _params: &GenParams,
            _cancel: &Arc<AtomicBool>,
            on_delta: &mut dyn FnMut(Delta),
        ) -> anyhow::Result<ChatOutcome> {
            on_delta(Delta::Content("partial".into()));
            panic!("boom: generator panicked mid-stream")
        }
    }

    /// B23: a panicking generator must terminate the stream like a FAILURE, not like a success.
    ///
    /// The bug this pins is one of omission, so assert on what was missing: an error frame, and a
    /// `failed` count. Both were absent while `[DONE]` was present, which is precisely what made a
    /// panic indistinguishable from a short completion on the wire.
    #[tokio::test]
    async fn streaming_panic_is_reported_as_a_failure() {
        let g: Arc<dyn ChatGenerator> = Arc::new(PanicGen);
        let state = AppState::new(g, "m", 1, Arc::new(Config::default()));
        let stats = state.stats.clone();
        let router = build_router(state);
        // The panic is expected and its message lands in this test's captured output. No
        // `set_hook` to hide it: the hook is process-global and would also swallow the backtrace
        // of any test panicking on another thread meanwhile.
        let resp = router
            .oneshot(
                Request::builder()
                    .method("POST")
                    .uri("/v1/chat/completions")
                    .header("content-type", "application/json")
                    .body(Body::from(
                        r#"{"model":"m","messages":[{"role":"user","content":"hi"}],"stream":true}"#,
                    ))
                    .unwrap(),
            )
            .await
            .unwrap();
        let bytes = resp.into_body().collect().await.unwrap().to_bytes();
        let text = String::from_utf8(bytes.to_vec()).unwrap();

        assert!(
            text.contains("\"error\""),
            "a panicking generator must still put a terminal error frame on the wire: {text}"
        );
        assert!(text.contains("[DONE]"), "sentinel missing: {text}");
        assert!(
            !text.contains("\"finish_reason\":\"stop\""),
            "a panic must never look like a clean stop: {text}"
        );

        let w = stats.drain(Duration::from_secs(1));
        assert_eq!(w.failed, 1, "the panic must be counted as a failure");
        assert_eq!(
            w.completed, 1,
            "a failure is still a completed request for the interval line"
        );
        // The slot is released by the blocking task's unwind, which can land after the last
        // stream frame reaches this task; poll the gauge instead of racing it. A panic still has
        // to release it, so a gauge that never reaches zero fails the test.
        let wait = Duration::from_secs(2);
        let deadline = tokio::time::Instant::now() + wait;
        let mut active = stats.active.load(Ordering::Relaxed);
        while active != 0 {
            assert!(
                tokio::time::Instant::now() < deadline,
                "the slot gauge must be released by the unwind (active = {active} after {wait:?})"
            );
            tokio::time::sleep(Duration::from_millis(5)).await;
            active = stats.active.load(Ordering::Relaxed);
        }
    }

    /// The abort-on-disconnect decision, unit-tested without a socket: when the SSE `send` returns
    /// Err (receiver dropped), the callback must latch the per-request cancel flag. Full
    /// disconnect→GPU-slot-release is integration-only (needs a live generator + real client drop).
    #[test]
    fn send_failure_latches_the_cancel_flag() {
        let (tx, rx) = tokio::sync::mpsc::unbounded_channel::<Result<Event, Infallible>>();
        let cancel = AtomicBool::new(false);
        drop(rx); // simulate the client disconnecting: the receiver is gone.
        if tx.send(Ok(Event::default().data("x"))).is_err() {
            cancel.store(true, Ordering::Relaxed);
        }
        assert!(
            cancel.load(Ordering::Relaxed),
            "a failed send must latch the abort flag so the decode loop stops"
        );
    }

    // --- request / throughput logging (B10) ---------------------------------

    /// A finished request, spelled out so a test can fold one in without running a generator.
    ///
    /// Defaults to "all of its deltas are in window 0, which is still open" — the ordinary case
    /// where no drain intervened. [`rec_in_window`] is for the case that does.
    fn rec(prompt: u32, gen: u32, deltas: u64) -> ReqRecord {
        rec_in_window(prompt, gen, deltas, 0, deltas)
    }

    /// A finished request whose deltas landed in a specific stats window — the B24 shape.
    fn rec_in_window(
        prompt: u32,
        gen: u32,
        deltas: u64,
        window: u64,
        deltas_in_window: u64,
    ) -> ReqRecord {
        ReqRecord {
            prompt_tokens: prompt,
            gen_tokens: gen,
            deltas,
            window,
            deltas_in_window,
            prefill: Duration::from_millis(100),
            decode: Duration::from_millis(400),
            total: Duration::from_millis(500),
            finish: Finish::Stop,
        }
    }

    /// **The whole point of the periodic line.** Its numbers must describe the INTERVAL, so a drain
    /// has to leave the counters at zero — a cumulative counter would turn every rate into an
    /// average-since-boot, which looks plausible and is useless.
    ///
    /// Asserted by three consecutive intervals of the SAME wall length with DIFFERENT work in them:
    /// busy, half as busy, idle. Per-interval, the rates must go 10 → 5 → 0. Cumulative, they would
    /// go 10 → 15 → 15 (or 10 → 7.5 → 5 as an average), i.e. they could never fall — which is the
    /// exact failure this pins.
    #[test]
    fn stats_windows_cover_the_interval_and_never_accumulate() {
        let stats = ServeStats::default();
        let window = Duration::from_secs(2);

        for _ in 0..20 {
            stats.bump_gen(1);
        }
        stats.fold_completion(&rec(100, 20, 20));
        let busy = stats.drain(window);
        assert_eq!(
            (busy.prompt_tokens, busy.gen_tokens, busy.completed),
            (100, 20, 1)
        );
        assert!((busy.decode_tps() - 10.0).abs() < 1e-9, "{busy:?}");
        assert!((busy.prefill_tps() - 50.0).abs() < 1e-9, "{busy:?}");

        for _ in 0..10 {
            stats.bump_gen(1);
        }
        stats.fold_completion(&rec(20, 10, 10));
        let quieter = stats.drain(window);
        assert_eq!((quieter.prompt_tokens, quieter.gen_tokens), (20, 10));
        assert!(
            (quieter.decode_tps() - 5.0).abs() < 1e-9,
            "the second interval must report only ITS OWN 10 tokens: {quieter:?}"
        );
        assert!(
            quieter.decode_tps() < busy.decode_tps() && quieter.prefill_tps() < busy.prefill_tps(),
            "half the work in the same wall time must report a LOWER rate: {busy:?} then {quieter:?}"
        );

        let idle = stats.drain(window);
        assert_eq!(
            (idle.gen_tokens, idle.prompt_tokens, idle.completed),
            (0, 0, 0)
        );
        assert_eq!(idle.decode_tps(), 0.0);
        assert!(
            !idle.has_activity(),
            "an interval with nothing in it must emit no line: {idle:?}"
        );
    }

    /// The live per-delta count is an ESTIMATE (a delta is a text piece, not necessarily a token);
    /// `ChatOutcome` is authoritative. Whichever way they disagree, the interval total must end up
    /// on the authoritative number.
    #[test]
    fn the_live_delta_count_is_reconciled_against_the_real_token_count() {
        // Generator emitted 3 pieces but really decoded 5 tokens.
        let under = ServeStats::default();
        for _ in 0..3 {
            under.bump_gen(1);
        }
        under.fold_completion(&rec(1, 5, 3));
        assert_eq!(under.drain(Duration::from_secs(1)).gen_tokens, 5);

        // …and the other way: 6 pieces for 4 tokens.
        let over = ServeStats::default();
        for _ in 0..6 {
            over.bump_gen(1);
        }
        over.fold_completion(&rec(1, 4, 6));
        assert_eq!(over.drain(Duration::from_secs(1)).gen_tokens, 4);
    }

    /// B24: a correction must never be paid for out of a DIFFERENT request's interval.
    ///
    /// The reconciliation above only works because nothing drains between the deltas and the
    /// completion. When a reporter tick lands in that gap the deltas have already been published,
    /// and the retraction used to come out of whatever was generating next.
    #[test]
    fn a_correction_never_retracts_another_requests_tokens() {
        let s = ServeStats::default();

        // Request A emits two deltas, and the reporter ticks before A finishes.
        let mut a = ReqTally::new();
        a.on_text_delta(&s);
        a.on_text_delta(&s);
        let w1 = s.drain(Duration::from_secs(1));
        assert_eq!(w1.gen_tokens, 2, "the open window had A's two deltas");

        // Request B is now generating and puts three real tokens into the new window.
        let mut b = ReqTally::new();
        for _ in 0..3 {
            b.on_text_delta(&s);
        }

        // A completes: it really produced ONE token, so its live estimate was 1 too high. That
        // overcount is in a window that has already been reported and cannot be taken back.
        s.fold_completion(&a.finish(
            ChatOutcome {
                finish: Finish::Stop,
                prompt_tokens: 1,
                completion_tokens: 1,
                cached_tokens: 0,
            },
            Finish::Stop,
        ));

        let w2 = s.drain(Duration::from_secs(1));
        assert_eq!(
            w2.gen_tokens, 3,
            "B's three tokens must survive A's correction — the −1 belongs to a closed window"
        );
    }

    /// The other half of B24: while the window is still open, a correction DOES apply — clamped to
    /// this request's own contribution, so it can never dig into tokens it did not put there.
    #[test]
    fn a_correction_applies_within_the_open_window_and_is_clamped_to_its_own_deltas() {
        let s = ServeStats::default();
        let mut a = ReqTally::new();
        for _ in 0..4 {
            a.on_text_delta(&s);
        }
        // No drain: A's deltas are still in the open window, so its −2 lands.
        s.fold_completion(&a.finish(
            ChatOutcome {
                finish: Finish::Stop,
                prompt_tokens: 1,
                completion_tokens: 2,
                cached_tokens: 0,
            },
            Finish::Stop,
        ));
        assert_eq!(s.drain(Duration::from_secs(1)).gen_tokens, 2);

        // A request claiming FEWER tokens than it has deltas in this window can still only retract
        // what it contributed: 1 delta here, so a −3 becomes −1 and the other request keeps its 5.
        let s = ServeStats::default();
        let mut c = ReqTally::new();
        c.on_text_delta(&s);
        for _ in 0..5 {
            s.bump_gen(1); // another request's tokens, same window
        }
        let mut r = c.finish(
            ChatOutcome {
                finish: Finish::Stop,
                prompt_tokens: 0,
                completion_tokens: 0,
                cached_tokens: 0,
            },
            Finish::Stop,
        );
        r.deltas = 4; // pretend 4 deltas were seen, only 1 of them in this window
        s.fold_completion(&r);
        assert_eq!(
            s.drain(Duration::from_secs(1)).gen_tokens,
            5,
            "the retraction is capped at this request's own contribution to the window"
        );
    }

    /// Activity-only, and what counts as activity. A request that is mid-generation has produced no
    /// completed tokens yet, but the server is plainly busy — so `active`/`queued` alone must be
    /// enough to emit a line, or a single long generation would log nothing until it ended. An
    /// interval with none of it emits nothing: there is no idle heartbeat, by decision.
    #[test]
    fn in_flight_requests_are_activity_and_an_empty_interval_is_not() {
        let stats = Arc::new(ServeStats::default());
        let w = Duration::from_secs(1);
        assert!(!stats.drain(w).has_activity(), "idle must be silent");

        let generating = ActiveGuard::new(stats.clone());
        assert!(
            stats.drain(w).has_activity(),
            "a generation in flight is activity even before it yields a token"
        );
        drop(generating);
        assert!(!stats.drain(w).has_activity());

        let waiting = QueuedGuard::new(stats.clone());
        assert!(
            stats.drain(w).has_activity(),
            "a request queued for a slot is activity"
        );
        drop(waiting);
        assert!(!stats.drain(w).has_activity());
    }

    /// The gauges are RAII, so the interesting case is the abnormal exit: a guard dropped while
    /// unwinding must still put the gauge back, or one panicking request leaves the server looking
    /// permanently busy.
    #[test]
    fn the_active_gauge_is_released_by_an_unwinding_panic() {
        let stats = Arc::new(ServeStats::default());
        let inner = stats.clone();
        let caught = std::panic::catch_unwind(std::panic::AssertUnwindSafe(move || {
            let _active = ActiveGuard::new(inner);
            panic!("decode closure blew up");
        }));
        assert!(caught.is_err(), "the panic must have happened");
        assert_eq!(stats.active.load(Ordering::Relaxed), 0);
    }

    /// `serve.stats_interval_secs`: 5 s by default, `0` switches the periodic line OFF.
    #[test]
    fn stats_interval_defaults_to_five_seconds_and_zero_disables_it() {
        let mut cfg = Config::default();
        assert_eq!(stats_interval(&cfg), Some(Duration::from_secs(5)));
        cfg.serve.stats_interval_secs = 0;
        assert_eq!(stats_interval(&cfg), None, "0 => no periodic line at all");
        cfg.serve.stats_interval_secs = 30;
        assert_eq!(stats_interval(&cfg), Some(Duration::from_secs(30)));
    }

    /// KV slot occupancy is `busy/total` across every hosted model — the number the periodic line
    /// reports. It has to count HELD permits, not available ones.
    #[tokio::test]
    async fn slot_occupancy_counts_held_permits_across_models() {
        let a: Arc<dyn ChatGenerator> = Arc::new(EchoGen("alpha"));
        let b: Arc<dyn ChatGenerator> = Arc::new(EchoGen("beta"));
        let state = AppState::multi(
            vec![("alpha".into(), a, 3), ("beta".into(), b, 1)],
            Arc::new(Config::default()),
        );
        assert_eq!(state.slot_occupancy(), (0, 4));
        let held = state.models[0].slots.clone().acquire_owned().await.unwrap();
        assert_eq!(state.slot_occupancy(), (1, 4));
        let held2 = state.models[1].slots.clone().acquire_owned().await.unwrap();
        assert_eq!(state.slot_occupancy(), (2, 4));
        drop(held);
        drop(held2);
        assert_eq!(state.slot_occupancy(), (0, 4));
    }

    /// Request ids are a monotonic counter, NOT a clock reading: two requests admitted in the same
    /// millisecond must still be tellable apart in the log.
    #[test]
    fn request_ids_are_monotonic_and_distinct() {
        // STRICTLY increasing rather than dense: the counter is process-wide and the rest of the
        // suite is minting ids from other threads at the same time, so the gaps are the mechanism
        // working, not a failure. What must hold is that no id is ever reissued or reused.
        let ids: Vec<u64> = (0..1000).map(|_| next_req_id()).collect();
        assert!(
            ids.windows(2).all(|w| w[1] > w[0]),
            "ids must increase monotonically"
        );
        let unique: std::collections::HashSet<u64> = ids.iter().copied().collect();
        assert_eq!(unique.len(), ids.len(), "ids must never repeat");
    }

    /// End to end through the real non-streaming path: the request's tallies reach the shared
    /// counters exactly once, with the generator's OWN token counts — `EchoGen` sends one delta but
    /// reports two completion tokens, so this also proves the reconciliation runs on the live path
    /// and not only in its unit test.
    #[tokio::test]
    async fn a_served_request_folds_its_counts_into_the_window() {
        let stats: Arc<ServeStats> = Arc::default();
        let ctx = ReqCtx {
            stats: stats.clone(),
            ..test_ctx(None, false)
        };
        let resp = non_streaming(
            deadline_entry(Arc::new(EchoGen("alpha"))),
            None,
            user_msg(),
            None,
            None,
            GenParams::default(),
            ctx,
        )
        .await;
        assert_eq!(resp.status(), StatusCode::OK);
        let w = stats.drain(Duration::from_secs(1));
        assert_eq!(
            (w.prompt_tokens, w.gen_tokens, w.completed, w.failed),
            (3, 2, 1, 0),
            "EchoGen reports prompt_tokens=3, completion_tokens=2 for one request: {w:?}"
        );
        assert_eq!(
            (w.active, w.queued),
            (0, 0),
            "both gauges must be back at zero once the request is answered"
        );
    }

    /// A failed generation is still a completed request, and it is counted as a FAILURE — a server
    /// erroring on everything must not look idle.
    #[tokio::test]
    async fn a_failed_request_is_counted_as_a_failure() {
        let stats: Arc<ServeStats> = Arc::default();
        let ctx = ReqCtx {
            stats: stats.clone(),
            ..test_ctx(None, false)
        };
        let resp = non_streaming(
            deadline_entry(Arc::new(FailGen)),
            None,
            user_msg(),
            None,
            None,
            GenParams::default(),
            ctx,
        )
        .await;
        assert_eq!(resp.status(), StatusCode::INTERNAL_SERVER_ERROR);
        let w = stats.drain(Duration::from_secs(1));
        assert_eq!((w.completed, w.failed), (1, 1), "{w:?}");
        assert!(
            w.has_activity(),
            "an interval of failures is not an idle one"
        );
    }

    // --- wire contract: usage, context length, body rejections, hang-ups ----

    /// POST `body` to the chat route of `router` with a JSON content type.
    async fn post_chat(router: Router, body: &str) -> Response {
        router
            .oneshot(
                Request::builder()
                    .method("POST")
                    .uri("/v1/chat/completions")
                    .header("content-type", "application/json")
                    .body(Body::from(body.to_owned()))
                    .unwrap(),
            )
            .await
            .unwrap()
    }

    /// A generator that counts how often the server asks for its vocabulary size.
    struct VocabCountingGen(Arc<AtomicU64>);
    impl ChatGenerator for VocabCountingGen {
        fn status(&self) -> GeneratorStatus {
            cpu_status()
        }

        fn vocab_size(&self) -> usize {
            self.0.fetch_add(1, Ordering::Relaxed);
            TEST_VOCAB
        }

        fn chat(
            &self,
            _messages: &[ChatMessage],
            _tools: Option<&serde_json::Value>,
            _tool_choice: Option<&str>,
            _params: &GenParams,
            _cancel: &Arc<AtomicBool>,
            on_delta: &mut dyn FnMut(Delta),
        ) -> anyhow::Result<ChatOutcome> {
            on_delta(Delta::Content("ok".into()));
            Ok(ChatOutcome {
                finish: Finish::Stop,
                prompt_tokens: 1,
                completion_tokens: 1,
                cached_tokens: 0,
            })
        }
    }

    /// The vocabulary size is asked for only when a request carries a `logit_bias` to check: a
    /// request without one must not pay for it.
    #[tokio::test]
    async fn the_vocab_size_is_read_only_for_a_logit_bias() {
        let calls = Arc::new(AtomicU64::new(0));
        let gen: Arc<dyn ChatGenerator> = Arc::new(VocabCountingGen(calls.clone()));
        let base = r#""model":"m","messages":[{"role":"user","content":"hi"}]"#;
        for extra in ["", r#","logit_bias":{}"#, r#","logit_bias":null"#] {
            let resp = post_chat(router_for(gen.clone()), &format!("{{{base}{extra}}}")).await;
            assert_eq!(resp.status(), StatusCode::OK);
        }
        assert_eq!(calls.load(Ordering::Relaxed), 0, "asked without a bias");
        let body = format!(r#"{{{base},"logit_bias":{{"3":-100}}}}"#);
        let resp = post_chat(router_for(gen), &body).await;
        assert_eq!(resp.status(), StatusCode::OK);
        assert_eq!(calls.load(Ordering::Relaxed), 1, "the bias was not checked");
    }

    /// The new request checks answer an OpenAI-shaped 400 naming the parameter, on a streaming
    /// request as well — the `logit_bias` vocabulary check included, which needs the routed
    /// generator — and the neutral values still get a reply.
    #[tokio::test]
    async fn unsupported_and_invalid_sampling_fields_are_400s() {
        let gen: Arc<dyn ChatGenerator> = Arc::new(EchoGen("a"));
        let base = r#""model":"m","messages":[{"role":"user","content":"hi"}]"#;
        let vocab = TEST_VOCAB;
        for stream in [false, true] {
            for (extra, param) in [
                (r#""n":2"#.to_string(), "n"),
                (r#""logprobs":true"#.to_string(), "logprobs"),
                (r#""top_logprobs":2"#.to_string(), "top_logprobs"),
                (r#""min_p":2"#.to_string(), "min_p"),
                (r#""logit_bias":{"1":-150}"#.to_string(), "logit_bias"),
                (format!(r#""logit_bias":{{"{vocab}":-100}}"#), "logit_bias"),
                (
                    r#""logit_bias":{"5":-100,"+5":-100}"#.to_string(),
                    "logit_bias",
                ),
                (r#""n":"2""#.to_string(), "n"),
                (r#""top_logprobs":1.5"#.to_string(), "top_logprobs"),
            ] {
                let body = format!(r#"{{{base},"stream":{stream},{extra}}}"#);
                let resp = post_chat(router_for(gen.clone()), &body).await;
                assert_eq!(resp.status(), StatusCode::BAD_REQUEST, "{body}");
                let bytes = resp.into_body().collect().await.unwrap().to_bytes();
                let v: serde_json::Value = serde_json::from_slice(&bytes).unwrap();
                assert_eq!(v["error"]["type"], "invalid_request_error", "{body}");
                assert_eq!(v["error"]["param"], param, "{body}");
            }
        }
        let last = vocab - 1;
        let body = format!(
            r#"{{{base},"n":1.0,"logprobs":false,"top_logprobs":0,"min_p":0.1,
                "logit_bias":{{"{last}":-100}}}}"#
        );
        let resp = post_chat(router_for(gen), &body).await;
        assert_eq!(resp.status(), StatusCode::OK, "{body}");
    }

    fn router_for(generator: Arc<dyn ChatGenerator>) -> Router {
        build_router(AppState::new(
            generator,
            "m",
            1,
            Arc::new(Config::default()),
        ))
    }

    /// A generator that records the tenant each request reached it with, on both generation routes.
    struct TenantRecorder(std::sync::Mutex<Vec<Option<u32>>>);
    impl ChatGenerator for TenantRecorder {
        fn status(&self) -> GeneratorStatus {
            cpu_status()
        }

        fn vocab_size(&self) -> usize {
            TEST_VOCAB
        }

        fn chat(
            &self,
            _messages: &[ChatMessage],
            _tools: Option<&serde_json::Value>,
            _tool_choice: Option<&str>,
            params: &GenParams,
            _cancel: &Arc<AtomicBool>,
            on_delta: &mut dyn FnMut(Delta),
        ) -> anyhow::Result<ChatOutcome> {
            self.0.lock().unwrap().push(params.tenant);
            on_delta(Delta::Content("ok".into()));
            Ok(ChatOutcome {
                finish: Finish::Stop,
                prompt_tokens: 1,
                completion_tokens: 1,
                cached_tokens: 0,
            })
        }

        fn complete(
            &self,
            _prompt: &str,
            params: &GenParams,
            _cancel: &Arc<AtomicBool>,
            on_text: &mut dyn FnMut(&str),
        ) -> anyhow::Result<ChatOutcome> {
            self.0.lock().unwrap().push(params.tenant);
            on_text("ok");
            Ok(ChatOutcome {
                finish: Finish::Stop,
                prompt_tokens: 1,
                completion_tokens: 1,
                cached_tokens: 0,
            })
        }
    }

    /// Each API key is its own tenant when `serve.prefix_cache_per_key` is on, on the chat and the
    /// completions route alike: the same key is the same tenant every time, two keys are two, and
    /// the tenant is a position, never the token. With the setting off every request is untenanted,
    /// whichever key it carries, so the one shared cache is what it always was.
    #[tokio::test]
    async fn the_tenant_follows_the_key_only_when_the_cache_is_partitioned() {
        let route = |uri: &str, key: &str| {
            let body = match uri {
                "/v1/chat/completions" => {
                    r#"{"model":"m","messages":[{"role":"user","content":"hi"}]}"#
                }
                _ => r#"{"model":"m","prompt":"hi"}"#,
            };
            Request::builder()
                .method("POST")
                .uri(uri)
                .header("content-type", "application/json")
                .header("authorization", format!("Bearer {key}"))
                .body(Body::from(body))
                .unwrap()
        };
        for (per_key, want) in [
            (true, [Some(0), Some(1), Some(0), Some(1)]),
            (false, [None; 4]),
        ] {
            let rec = Arc::new(TenantRecorder(Default::default()));
            let mut cfg = Config::default();
            cfg.serve.api_keys = Some(vec!["alpha".into(), "beta".into()]);
            cfg.serve.prefix_cache_per_key = per_key;
            let router = build_router(AppState::new(rec.clone(), "m", 1, Arc::new(cfg)));
            for (uri, key) in [
                ("/v1/chat/completions", "alpha"),
                ("/v1/chat/completions", "beta"),
                ("/v1/completions", "alpha"),
                ("/v1/completions", "beta"),
            ] {
                let resp = router.clone().oneshot(route(uri, key)).await.unwrap();
                assert_eq!(resp.status(), StatusCode::OK, "{uri} {key}");
            }
            assert_eq!(
                *rec.0.lock().unwrap(),
                want,
                "serve.prefix_cache_per_key = {per_key}"
            );
        }
    }

    /// With the partition on and no key to partition by, the server refuses to start: it would look
    /// on and do nothing. Keys that are all empty count as none, as they do for auth.
    #[test]
    fn a_partitioned_cache_without_a_key_is_refused_at_startup() {
        let mut cfg = Config::default();
        assert!(check_prefix_cache_partition(&cfg).is_ok(), "off, no key");
        cfg.serve.prefix_cache_per_key = true;
        for keys in [None, Some(vec![]), Some(vec![String::new()])] {
            cfg.serve.api_keys = keys.clone();
            let e = check_prefix_cache_partition(&cfg).unwrap_err().to_string();
            assert!(e.contains("serve.api_keys"), "{keys:?}: {e}");
        }
        cfg.serve.api_keys = Some(vec!["k".into()]);
        assert!(check_prefix_cache_partition(&cfg).is_ok(), "on, one key");
    }

    /// The refusal is on the path every server start takes, before the port is bound.
    #[tokio::test]
    async fn serving_with_a_partitioned_cache_and_no_key_fails_before_binding() {
        let mut cfg = Config::default();
        cfg.serve.prefix_cache_per_key = true;
        let state = AppState::headless("m", Arc::new(cfg));
        let e = serve_state(state, "127.0.0.1:0".parse().unwrap())
            .await
            .unwrap_err()
            .to_string();
        assert!(e.contains("serve.api_keys"), "{e}");
    }

    /// A generator whose prompt was mostly served from the KV prefix cache: 20 prompt tokens, 19
    /// of them cached, so only 1 was prefilled.
    struct CachedPrefixGen;
    impl ChatGenerator for CachedPrefixGen {
        fn status(&self) -> GeneratorStatus {
            cpu_status()
        }

        fn vocab_size(&self) -> usize {
            TEST_VOCAB
        }

        fn chat(
            &self,
            _messages: &[ChatMessage],
            _tools: Option<&serde_json::Value>,
            _tool_choice: Option<&str>,
            _params: &GenParams,
            _cancel: &Arc<AtomicBool>,
            on_delta: &mut dyn FnMut(Delta),
        ) -> anyhow::Result<ChatOutcome> {
            on_delta(Delta::Content("ok".into()));
            Ok(ChatOutcome {
                finish: Finish::Stop,
                prompt_tokens: 20,
                completion_tokens: 1,
                cached_tokens: 19,
            })
        }
    }

    /// B83: `usage.prompt_tokens` is the whole prompt and the cached part is reported under
    /// `prompt_tokens_details.cached_tokens` — while the throughput counters still count only the
    /// one token that was actually prefilled.
    #[tokio::test]
    async fn usage_counts_the_whole_prompt_and_reports_the_cached_part() {
        let g: Arc<dyn ChatGenerator> = Arc::new(CachedPrefixGen);
        let state = AppState::new(g, "m", 1, Arc::new(Config::default()));
        let stats = state.stats.clone();
        let resp = post_chat(
            build_router(state),
            r#"{"model":"m","messages":[{"role":"user","content":"hi"}]}"#,
        )
        .await;
        let v = body_json(resp).await;
        assert_eq!(v["usage"]["prompt_tokens"], 20);
        assert_eq!(v["usage"]["prompt_tokens_details"]["cached_tokens"], 19);
        assert_eq!(v["usage"]["total_tokens"], 21);
        let w = stats.drain(Duration::from_secs(1));
        assert_eq!(w.prompt_tokens, 1, "only the prefilled token is throughput");
    }

    /// The SSE frames of a streamed response, `data:` payloads in order.
    async fn sse_frames(resp: Response) -> Vec<String> {
        let bytes = resp.into_body().collect().await.unwrap().to_bytes();
        String::from_utf8(bytes.to_vec())
            .unwrap()
            .lines()
            .filter_map(|l| l.strip_prefix("data: ").map(str::to_owned))
            .collect()
    }

    /// B137: `stream_options.include_usage` ends the stream with one chunk carrying `usage` and an
    /// empty `choices` array, after the finish chunk and before `[DONE]`. Without the option, no
    /// chunk carries `usage`.
    #[tokio::test]
    async fn include_usage_ends_the_stream_with_a_usage_chunk() {
        let body = r#"{"model":"m","messages":[{"role":"user","content":"hi"}],"stream":true,
                       "stream_options":{"include_usage":true}}"#;
        let frames = sse_frames(post_chat(router_for(Arc::new(CachedPrefixGen)), body).await).await;
        let n = frames.len();
        assert!(n >= 3, "{frames:?}");
        assert_eq!(frames[n - 1], "[DONE]");
        let usage: serde_json::Value = serde_json::from_str(&frames[n - 2]).unwrap();
        assert_eq!(usage["choices"], serde_json::json!([]), "{frames:?}");
        assert_eq!(usage["usage"]["prompt_tokens"], 20);
        assert_eq!(usage["usage"]["completion_tokens"], 1);
        assert_eq!(usage["usage"]["prompt_tokens_details"]["cached_tokens"], 19);
        let finish: serde_json::Value = serde_json::from_str(&frames[n - 3]).unwrap();
        assert_eq!(finish["choices"][0]["finish_reason"], "stop", "{frames:?}");

        let body = r#"{"model":"m","messages":[{"role":"user","content":"hi"}],"stream":true}"#;
        let frames = sse_frames(post_chat(router_for(Arc::new(CachedPrefixGen)), body).await).await;
        assert!(
            frames.iter().all(|f| !f.contains("\"usage\"")),
            "usage was not asked for: {frames:?}"
        );
    }

    /// `logprobs` on a non-streaming chat reply: the chosen token's text, bytes and probability,
    /// plus the requested alternatives.
    #[tokio::test]
    async fn logprobs_are_returned_on_the_non_streaming_choice() {
        let body = r#"{"model":"m","messages":[{"role":"user","content":"hi"}],
                       "logprobs":true,"top_logprobs":1}"#;
        let v = body_json(post_chat(router_for(Arc::new(LogprobGen)), body).await).await;
        assert_eq!(v["choices"][0]["message"]["content"], "hi");
        let lp = &v["choices"][0]["logprobs"]["content"][0];
        assert_eq!(lp["id"], 7);
        assert_eq!(lp["token"], "hi");
        assert_eq!(lp["bytes"], serde_json::json!([104, 105]));
        assert_eq!(lp["logprob"], -0.25);
        assert_eq!(lp["top_logprobs"][0]["id"], 9);
        assert_eq!(lp["top_logprobs"][0]["token"], "ho");
        assert_eq!(lp["top_logprobs"][0]["logprob"], -1.5);
    }

    /// `top_logprobs: 0` asks for the chosen tokens' log probabilities with no alternatives.
    #[tokio::test]
    async fn zero_top_logprobs_returns_entries_without_alternatives() {
        let body = r#"{"model":"m","messages":[{"role":"user","content":"hi"}],
                       "logprobs":true,"top_logprobs":0}"#;
        let v = body_json(post_chat(router_for(Arc::new(LogprobGen)), body).await).await;
        let lp = &v["choices"][0]["logprobs"]["content"][0];
        assert_eq!(lp["token"], "hi");
        assert_eq!(lp["logprob"], -0.25);
        assert_eq!(lp["top_logprobs"], serde_json::json!([]));
    }

    /// A streamed reply carries the token's logprob on the SAME chunk as its text, which is what
    /// an OpenAI client pairs together.
    #[tokio::test]
    async fn logprobs_ride_the_streaming_text_chunk() {
        let body = r#"{"model":"m","messages":[{"role":"user","content":"hi"}],
                       "stream":true,"logprobs":true,"top_logprobs":1}"#;
        let frames = sse_frames(post_chat(router_for(Arc::new(LogprobGen)), body).await).await;
        let chunk = frames
            .iter()
            .filter(|f| *f != "[DONE]")
            .map(|f| serde_json::from_str::<serde_json::Value>(f).unwrap())
            .find(|v| v["choices"][0]["delta"]["content"] == "hi")
            .expect("a content chunk");
        let lp = &chunk["choices"][0]["logprobs"]["content"][0];
        assert_eq!(lp["token"], "hi");
        assert_eq!(lp["logprob"], -0.25);
        assert_eq!(lp["top_logprobs"][0]["token"], "ho");
    }

    /// A backend that cannot report logprobs answers a `400` naming the field instead of a reply
    /// without them.
    #[tokio::test]
    async fn logprobs_on_a_backend_without_them_is_a_400() {
        let body = r#"{"model":"m","messages":[{"role":"user","content":"hi"}],
                       "logprobs":true}"#;
        let resp = post_chat(router_for(Arc::new(EchoGen("a"))), body).await;
        assert_eq!(resp.status(), StatusCode::BAD_REQUEST);
        let v = body_json(resp).await;
        assert_eq!(v["error"]["param"], "logprobs");
    }

    /// A generator whose prompt does not fit the context.
    struct OverflowGen;
    impl ChatGenerator for OverflowGen {
        fn status(&self) -> GeneratorStatus {
            cpu_status()
        }

        fn vocab_size(&self) -> usize {
            TEST_VOCAB
        }

        fn chat(
            &self,
            _messages: &[ChatMessage],
            _tools: Option<&serde_json::Value>,
            _tool_choice: Option<&str>,
            _params: &GenParams,
            _cancel: &Arc<AtomicBool>,
            _on_delta: &mut dyn FnMut(Delta),
        ) -> anyhow::Result<ChatOutcome> {
            Err(ContextLengthExceeded {
                message: "too long".into(),
            }
            .into())
        }
    }

    /// B86: an over-long prompt is the client's to fix — `400 context_length_exceeded`, which
    /// OpenAI clients act on, not the `500` they retry unchanged.
    #[tokio::test]
    async fn an_over_long_prompt_is_a_400_context_length_exceeded() {
        let resp = post_chat(
            router_for(Arc::new(OverflowGen)),
            r#"{"model":"m","messages":[{"role":"user","content":"hi"}]}"#,
        )
        .await;
        assert_eq!(resp.status(), StatusCode::BAD_REQUEST);
        let v = body_json(resp).await;
        assert_eq!(v["error"]["type"], "invalid_request_error");
        assert_eq!(v["error"]["code"], "context_length_exceeded");
        assert_eq!(v["error"]["param"], "messages");
        assert_eq!(v["error"]["message"], "too long");
    }

    /// B86 on a stream: the `200` is already out, so the over-long prompt arrives as the terminal
    /// error frame — carrying the same typed error as the non-streaming `400`, not a generic
    /// `server_error` a client cannot tell from a crash — and `[DONE]` still closes the stream.
    #[tokio::test]
    async fn an_over_long_prompt_on_a_stream_is_a_typed_error_frame() {
        let frames = sse_frames(
            post_chat(
                router_for(Arc::new(OverflowGen)),
                r#"{"model":"m","messages":[{"role":"user","content":"hi"}],"stream":true}"#,
            )
            .await,
        )
        .await;
        assert_eq!(
            frames.last().map(String::as_str),
            Some("[DONE]"),
            "{frames:?}"
        );
        let err: serde_json::Value = frames
            .iter()
            .filter_map(|f| serde_json::from_str::<serde_json::Value>(f).ok())
            .find(|v| v.get("error").is_some())
            .expect("an error frame");
        assert_eq!(err["error"]["type"], "invalid_request_error");
        assert_eq!(err["error"]["code"], "context_length_exceeded");
        assert_eq!(err["error"]["param"], "messages");
        assert_eq!(err["error"]["message"], "too long");
    }

    /// B86: a body over the size limit is `413` and a body without a JSON content type `415` — not
    /// the `400` a malformed body gets — still in the OpenAI error envelope.
    #[tokio::test]
    async fn oversized_and_untyped_bodies_keep_their_status() {
        let huge = format!(
            r#"{{"model":"m","messages":[{{"role":"user","content":"{}"}}]}}"#,
            "x".repeat(3 << 20)
        );
        let resp = post_chat(router_for(Arc::new(EchoGen("a"))), &huge).await;
        assert_eq!(resp.status(), StatusCode::PAYLOAD_TOO_LARGE);
        assert_eq!(
            body_json(resp).await["error"]["type"],
            "invalid_request_error"
        );

        let resp = router_for(Arc::new(EchoGen("a")))
            .oneshot(
                Request::builder()
                    .method("POST")
                    .uri("/v1/chat/completions")
                    .body(Body::from(
                        r#"{"model":"m","messages":[{"role":"user","content":"hi"}]}"#,
                    ))
                    .unwrap(),
            )
            .await
            .unwrap();
        assert_eq!(resp.status(), StatusCode::UNSUPPORTED_MEDIA_TYPE);
        assert_eq!(
            body_json(resp).await["error"]["type"],
            "invalid_request_error"
        );

        // Malformed JSON stays a 400.
        let resp = post_chat(router_for(Arc::new(EchoGen("a"))), "{not json").await;
        assert_eq!(resp.status(), StatusCode::BAD_REQUEST);
    }

    /// B137: the bearer check runs on the headers, before the body is read. A client without a
    /// token whose body never finishes arriving still gets its 401 at once.
    #[tokio::test]
    async fn the_bearer_check_does_not_wait_for_the_body() {
        let mut cfg = Config::default();
        cfg.serve.api_keys = Some(vec!["s3cret".into()]);
        let g: Arc<dyn ChatGenerator> = Arc::new(EchoGen("a"));
        let router = build_router(AppState::new(g, "m", 1, Arc::new(cfg)));
        let never = futures_util::stream::pending::<Result<axum::body::Bytes, std::io::Error>>();
        let resp = tokio::time::timeout(
            Duration::from_secs(2),
            router.oneshot(
                Request::builder()
                    .method("POST")
                    .uri("/v1/chat/completions")
                    .header("content-type", "application/json")
                    .body(Body::from_stream(never))
                    .unwrap(),
            ),
        )
        .await
        .expect("an unauthenticated request waited for its body")
        .unwrap();
        assert_eq!(resp.status(), StatusCode::UNAUTHORIZED);
    }

    /// B137: `-1` is the "unset" sentinel llama.cpp-style clients send for `seed` and `max_tokens`;
    /// it is accepted as unset, and any other negative value is still refused.
    #[tokio::test]
    async fn minus_one_seed_and_max_tokens_mean_unset() {
        let p = GenParams::from_request(&req(
            r#"{"model":"m","messages":[],"seed":-1,"max_tokens":-1,"max_completion_tokens":-1}"#,
        ))
        .unwrap();
        assert_eq!((p.seed, p.max_tokens), (None, None));
        let p = GenParams::from_request(&req(
            r#"{"model":"m","messages":[],"seed":18446744073709551615,"max_tokens":7}"#,
        ))
        .unwrap();
        assert_eq!((p.seed, p.max_tokens), (Some(u64::MAX), Some(7)));
        for bad in [
            r#""seed":-2"#,
            r#""max_tokens":-5"#,
            r#""max_tokens":4294967296"#,
        ] {
            let raw = format!(r#"{{"model":"m","messages":[],{bad}}}"#);
            assert!(serde_json::from_str::<ChatRequest>(&raw).is_err(), "{bad}");
        }

        let resp = post_chat(
            router_for(Arc::new(EchoGen("a"))),
            r#"{"model":"m","messages":[{"role":"user","content":"hi"}],"seed":-1,"max_tokens":-1}"#,
        )
        .await;
        assert_eq!(resp.status(), StatusCode::OK);
    }

    /// Sits in a "prefill" that emits nothing, polling `cancel` the way a real prefill loop does,
    /// and records whether the latch reached it. Bounded, so a broken hang-up path fails the test
    /// instead of hanging it.
    struct HangGen {
        entered: Arc<AtomicBool>,
        cancelled: Arc<AtomicBool>,
    }
    impl ChatGenerator for HangGen {
        fn status(&self) -> GeneratorStatus {
            cpu_status()
        }

        fn vocab_size(&self) -> usize {
            TEST_VOCAB
        }

        fn chat(
            &self,
            _messages: &[ChatMessage],
            _tools: Option<&serde_json::Value>,
            _tool_choice: Option<&str>,
            _params: &GenParams,
            cancel: &Arc<AtomicBool>,
            _on_delta: &mut dyn FnMut(Delta),
        ) -> anyhow::Result<ChatOutcome> {
            self.entered.store(true, Ordering::Relaxed);
            let started = Instant::now();
            while started.elapsed() < Duration::from_secs(5) {
                if cancel.load(Ordering::Relaxed) {
                    self.cancelled.store(true, Ordering::Relaxed);
                    break;
                }
                std::thread::sleep(Duration::from_millis(2));
            }
            Ok(ChatOutcome {
                finish: Finish::Stop,
                prompt_tokens: 1,
                completion_tokens: 0,
                cached_tokens: 0,
            })
        }
    }

    /// Wait (bounded) for `flag` to be set.
    async fn eventually(flag: &AtomicBool, within: Duration) -> bool {
        let started = Instant::now();
        while !flag.load(Ordering::Relaxed) {
            if started.elapsed() > within {
                return false;
            }
            tokio::time::sleep(Duration::from_millis(5)).await;
        }
        true
    }

    /// Serve a [`HangGen`] on a real socket, send one chat request, hang up once the generation
    /// is running, and report whether the hang-up reached the generator's `cancel` latch.
    async fn hang_up_reaches_the_generator(stream: bool) -> bool {
        use tokio::io::AsyncWriteExt;
        let entered = Arc::new(AtomicBool::new(false));
        let cancelled = Arc::new(AtomicBool::new(false));
        let g: Arc<dyn ChatGenerator> = Arc::new(HangGen {
            entered: entered.clone(),
            cancelled: cancelled.clone(),
        });
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap();
        let router = router_for(g);
        let server = tokio::spawn(async move { axum::serve(listener, router).await });
        let mut sock = tokio::net::TcpStream::connect(addr).await.unwrap();
        let body = format!(
            r#"{{"model":"m","messages":[{{"role":"user","content":"hi"}}],"stream":{stream}}}"#
        );
        let head = format!(
            "POST /v1/chat/completions HTTP/1.1\r\nHost: localhost\r\n\
             Content-Type: application/json\r\nContent-Length: {}\r\n\r\n",
            body.len()
        );
        sock.write_all(head.as_bytes()).await.unwrap();
        sock.write_all(body.as_bytes()).await.unwrap();
        assert!(
            eventually(&entered, Duration::from_secs(2)).await,
            "the generation never started"
        );
        drop(sock);
        let reached = eventually(&cancelled, Duration::from_secs(2)).await;
        server.abort();
        reached
    }

    /// B85: a non-streaming client that hangs up mid-generation cancels it, so its slot is not
    /// held to `max_tokens` for nobody.
    #[tokio::test]
    async fn a_non_streaming_hang_up_cancels_the_generation() {
        assert!(hang_up_reaches_the_generator(false).await);
    }

    /// B85: a streaming client that hangs up while nothing is being sent — a long prefill — cancels
    /// the generation at once, not at the next delta.
    #[tokio::test]
    async fn a_streaming_hang_up_during_prefill_cancels_the_generation() {
        assert!(hang_up_reaches_the_generator(true).await);
    }

    // --- response_format, prompt counting, keep-alive, body limit ------------------------------

    fn format_of(raw: &str) -> Result<Option<ResponseFormat>, ParamError> {
        GenParams::from_request(&req(&format!(
            r#"{{"model":"m","messages":[],"response_format":{raw}}}"#
        )))
        .map(|p| p.response_format)
    }

    /// B137: `response_format` is validated into a value the generator acts on — `text` is no
    /// constraint, the two JSON kinds carry their schema — and a type or shape this server does
    /// not do is a `400` naming the field, never a quietly unconstrained reply.
    #[test]
    fn response_format_parses_and_refuses_what_it_cannot_do() {
        let schema =
            serde_json::json!({"type": "object", "properties": {"a": {"type": "integer"}}});
        assert_eq!(format_of("null"), Ok(None));
        assert_eq!(format_of(r#"{"type":"text"}"#), Ok(None));
        assert_eq!(
            format_of(r#"{"type":"json_object"}"#),
            Ok(Some(ResponseFormat::JsonObject))
        );
        assert_eq!(
            format_of(&format!(
                r#"{{"type":"json_schema",
                     "json_schema":{{"name":"x","strict":true,"schema":{schema}}}}}"#
            )),
            Ok(Some(ResponseFormat::JsonSchema(schema.clone())))
        );
        // llama.cpp's spelling: a schema beside `json_object`.
        assert_eq!(
            format_of(&format!(r#"{{"type":"json_object","schema":{schema}}}"#)),
            Ok(Some(ResponseFormat::JsonSchema(schema)))
        );
        assert_eq!(
            ResponseFormat::JsonObject.schema(),
            serde_json::json!({"type": "object"})
        );
        // `json_schema` with no schema, or a `null` one, is any JSON value.
        for any in [
            r#"{"type":"json_schema"}"#,
            r#"{"type":"json_schema","json_schema":{"name":"x"}}"#,
            r#"{"type":"json_schema","json_schema":{"name":"x","schema":null}}"#,
            r#"{"type":"json_schema","json_schema":null}"#,
        ] {
            assert_eq!(
                format_of(any),
                Ok(Some(ResponseFormat::JsonSchema(serde_json::json!({})))),
                "{any}"
            );
        }
        for bad in [
            r#"{"type":"xml"}"#,
            r#"{"type":"json_schema","json_schema":"x"}"#,
            r#"{"type":"json_schema","json_schema":{"schema":"object"}}"#,
            r#"{"type":"json_object","schema":[]}"#,
            r#""json_object""#,
            r#"{"kind":"json_object"}"#,
        ] {
            let e = format_of(bad).expect_err(bad);
            assert_eq!(e.param, "response_format", "{bad}");
        }
        assert!(format_of(r#"{"type":"xml"}"#)
            .unwrap_err()
            .message
            .contains("\"xml\""));
    }

    /// Records the `response_format` each `chat` call was handed.
    #[derive(Default)]
    struct FormatProbe(std::sync::Mutex<Vec<Option<ResponseFormat>>>);
    impl ChatGenerator for FormatProbe {
        fn status(&self) -> GeneratorStatus {
            cpu_status()
        }

        fn vocab_size(&self) -> usize {
            TEST_VOCAB
        }

        fn chat(
            &self,
            _messages: &[ChatMessage],
            _tools: Option<&serde_json::Value>,
            _tool_choice: Option<&str>,
            params: &GenParams,
            _cancel: &Arc<AtomicBool>,
            on_delta: &mut dyn FnMut(Delta),
        ) -> anyhow::Result<ChatOutcome> {
            self.0.lock().unwrap().push(params.response_format.clone());
            on_delta(Delta::Content("{}".into()));
            Ok(ChatOutcome {
                finish: Finish::Stop,
                prompt_tokens: 1,
                completion_tokens: 1,
                cached_tokens: 0,
            })
        }
    }

    /// Through the router: the validated format reaches the generator, and a bad one is a `400`
    /// before it does — on a stream as well, which must not open.
    #[tokio::test]
    async fn response_format_reaches_the_generator_or_is_a_400() {
        let probe = Arc::new(FormatProbe::default());
        let router = router_for(probe.clone());
        let ok = r#"{"model":"m","messages":[{"role":"user","content":"hi"}],
                     "response_format":{"type":"json_object"}}"#;
        assert_eq!(post_chat(router.clone(), ok).await.status(), StatusCode::OK);
        for stream in [false, true] {
            let bad = format!(
                r#"{{"model":"m","messages":[{{"role":"user","content":"hi"}}],"stream":{stream},
                     "response_format":{{"type":"yaml"}}}}"#
            );
            let resp = post_chat(router.clone(), &bad).await;
            assert_eq!(resp.status(), StatusCode::BAD_REQUEST, "stream={stream}");
            let v = body_json(resp).await;
            assert_eq!(v["error"]["type"], "invalid_request_error");
            assert_eq!(v["error"]["param"], "response_format");
        }
        assert_eq!(
            *probe.0.lock().unwrap(),
            vec![Some(ResponseFormat::JsonObject)]
        );
    }

    /// A generator that refuses every request as the client's fault, either before generating
    /// (`prepare`) or — like a generator without a count — only from `chat`.
    struct RefuseGen {
        in_count: bool,
        chats: AtomicU64,
    }
    impl RefuseGen {
        fn refusal() -> anyhow::Error {
            ParamError {
                param: "response_format",
                message: "response_format cannot be enforced: unsupported keyword".into(),
            }
            .into()
        }
    }
    impl ChatGenerator for RefuseGen {
        fn status(&self) -> GeneratorStatus {
            cpu_status()
        }

        fn vocab_size(&self) -> usize {
            TEST_VOCAB
        }

        fn prepare(
            &self,
            _messages: &[ChatMessage],
            _tools: Option<&serde_json::Value>,
            _tool_choice: Option<&str>,
            _params: &GenParams,
        ) -> anyhow::Result<Option<PreparedRequest>> {
            if self.in_count {
                Err(Self::refusal())
            } else {
                Ok(None)
            }
        }

        fn chat(
            &self,
            _messages: &[ChatMessage],
            _tools: Option<&serde_json::Value>,
            _tool_choice: Option<&str>,
            _params: &GenParams,
            _cancel: &Arc<AtomicBool>,
            _on_delta: &mut dyn FnMut(Delta),
        ) -> anyhow::Result<ChatOutcome> {
            self.chats.fetch_add(1, Ordering::Relaxed);
            Err(Self::refusal())
        }
    }

    /// A [`ParamError`] from a generator is the client's fault: a `400` naming the field. Raised
    /// by `prepare` it is answered before the request is queued — a streamed request gets a
    /// real `400`, and `chat` never runs. Raised only by `chat` (a generator that cannot count)
    /// it is still a `400` unstreamed, and a typed error frame on a stream.
    #[tokio::test]
    async fn a_generator_param_error_is_a_400() {
        let body = |stream: bool| {
            format!(
                r#"{{"model":"m","messages":[{{"role":"user","content":"hi"}}],"stream":{stream}}}"#
            )
        };
        let early = Arc::new(RefuseGen {
            in_count: true,
            chats: AtomicU64::new(0),
        });
        for stream in [false, true] {
            let resp = post_chat(router_for(early.clone()), &body(stream)).await;
            assert_eq!(resp.status(), StatusCode::BAD_REQUEST, "stream={stream}");
            let v = body_json(resp).await;
            assert_eq!(v["error"]["param"], "response_format");
            assert_eq!(v["error"]["type"], "invalid_request_error");
        }
        assert_eq!(early.chats.load(Ordering::Relaxed), 0);

        let late = Arc::new(RefuseGen {
            in_count: false,
            chats: AtomicU64::new(0),
        });
        let resp = post_chat(router_for(late.clone()), &body(false)).await;
        assert_eq!(resp.status(), StatusCode::BAD_REQUEST);
        assert_eq!(body_json(resp).await["error"]["param"], "response_format");
        let frames = sse_frames(post_chat(router_for(late), &body(true)).await).await;
        let err: serde_json::Value = frames
            .iter()
            .filter_map(|f| serde_json::from_str::<serde_json::Value>(f).ok())
            .find(|v| v.get("error").is_some())
            .expect("an error frame");
        assert_eq!(err["error"]["type"], "invalid_request_error");
        assert_eq!(err["error"]["param"], "response_format");
    }

    /// A generator that prepares every request — its prompt `tokens` long against a context of
    /// `limit` — and counts what the server calls: `prepares`, `prepared` (`chat_prepared` handed
    /// back its own state) and `chats` (plain `chat`).
    #[derive(Default)]
    struct CountGen {
        tokens: u32,
        limit: Option<u32>,
        prepares: AtomicU64,
        prepared: AtomicU64,
        chats: AtomicU64,
    }

    /// The state [`CountGen`] prepares, which `chat_prepared` must get back.
    struct CountState(u32);
    impl ChatGenerator for CountGen {
        fn status(&self) -> GeneratorStatus {
            cpu_status()
        }

        fn vocab_size(&self) -> usize {
            TEST_VOCAB
        }

        fn prepare(
            &self,
            _messages: &[ChatMessage],
            _tools: Option<&serde_json::Value>,
            _tool_choice: Option<&str>,
            _params: &GenParams,
        ) -> anyhow::Result<Option<PreparedRequest>> {
            self.prepares.fetch_add(1, Ordering::Relaxed);
            Ok(Some(PreparedRequest::new(
                self.tokens,
                self.limit,
                CountState(self.tokens),
            )))
        }

        fn chat_prepared(
            &self,
            prepared: PreparedRequest,
            _messages: &[ChatMessage],
            _tools: Option<&serde_json::Value>,
            _tool_choice: Option<&str>,
            _params: &GenParams,
            _cancel: &Arc<AtomicBool>,
            on_delta: &mut dyn FnMut(Delta),
        ) -> anyhow::Result<ChatOutcome> {
            let CountState(tokens) = prepared.into_state().expect("our own prepared state");
            self.prepared.fetch_add(1, Ordering::Relaxed);
            on_delta(Delta::Content("ok".into()));
            Ok(ChatOutcome {
                finish: Finish::Stop,
                prompt_tokens: tokens,
                completion_tokens: 1,
                cached_tokens: 0,
            })
        }

        fn chat(
            &self,
            _messages: &[ChatMessage],
            _tools: Option<&serde_json::Value>,
            _tool_choice: Option<&str>,
            _params: &GenParams,
            _cancel: &Arc<AtomicBool>,
            on_delta: &mut dyn FnMut(Delta),
        ) -> anyhow::Result<ChatOutcome> {
            self.chats.fetch_add(1, Ordering::Relaxed);
            on_delta(Delta::Content("ok".into()));
            Ok(ChatOutcome {
                finish: Finish::Stop,
                prompt_tokens: self.tokens,
                completion_tokens: 1,
                cached_tokens: 0,
            })
        }
    }

    /// B10a/B82: an over-long prompt is refused from its count — `400 context_length_exceeded`
    /// in OpenAI's wording, on a stream too (no `200` and error frame), and before it takes a
    /// slot: here the only slot is held throughout, and the refusal still arrives at once. A
    /// prompt that fits, or a generator that knows no limit, generates as before.
    #[tokio::test]
    async fn an_over_long_prompt_is_refused_before_it_takes_a_slot() {
        let long = Arc::new(CountGen {
            tokens: 100,
            limit: Some(99),
            ..Default::default()
        });
        let state = AppState::new(long.clone(), "m", 1, Arc::new(Config::default()));
        let held = state.models[0].slots.clone().acquire_owned().await.unwrap();
        let router = build_router(state);
        for stream in [false, true] {
            let body = format!(
                r#"{{"model":"m","messages":[{{"role":"user","content":"hi"}}],"stream":{stream}}}"#
            );
            let resp =
                tokio::time::timeout(Duration::from_secs(2), post_chat(router.clone(), &body))
                    .await
                    .expect("an over-long prompt waited for a slot");
            assert_eq!(resp.status(), StatusCode::BAD_REQUEST, "stream={stream}");
            let v = body_json(resp).await;
            assert_eq!(v["error"]["code"], "context_length_exceeded");
            assert_eq!(v["error"]["param"], "messages");
            assert_eq!(
                v["error"]["message"],
                "This model's maximum context length is 99 tokens. However, your messages \
                 resulted in 100 tokens. Please reduce the length of the messages."
            );
        }
        drop(held);
        assert_eq!(long.prepared.load(Ordering::Relaxed), 0);
        assert_eq!(long.chats.load(Ordering::Relaxed), 0);

        for (tokens, limit) in [(99, Some(99)), (100_000, None)] {
            let g = Arc::new(CountGen {
                tokens,
                limit,
                ..Default::default()
            });
            let resp = post_chat(
                router_for(g.clone()),
                r#"{"model":"m","messages":[{"role":"user","content":"hi"}]}"#,
            )
            .await;
            assert_eq!(resp.status(), StatusCode::OK, "{tokens} / {limit:?}");
            assert_eq!(body_json(resp).await["usage"]["prompt_tokens"], tokens);
        }
    }

    /// Sleeps before its one delta: a long prefill, as the client sees it.
    struct SlowFirstToken(Duration);
    impl ChatGenerator for SlowFirstToken {
        fn status(&self) -> GeneratorStatus {
            cpu_status()
        }

        fn vocab_size(&self) -> usize {
            TEST_VOCAB
        }

        fn chat(
            &self,
            _messages: &[ChatMessage],
            _tools: Option<&serde_json::Value>,
            _tool_choice: Option<&str>,
            _params: &GenParams,
            _cancel: &Arc<AtomicBool>,
            on_delta: &mut dyn FnMut(Delta),
        ) -> anyhow::Result<ChatOutcome> {
            std::thread::sleep(self.0);
            on_delta(Delta::Content("late".into()));
            Ok(ChatOutcome {
                finish: Finish::Stop,
                prompt_tokens: 1,
                completion_tokens: 1,
                cached_tokens: 0,
            })
        }
    }

    /// The raw SSE body of a streamed reply with `sse_keepalive_secs = secs`, over a first token
    /// that takes longer than one interval.
    async fn slow_stream_body(secs: u64) -> String {
        let mut cfg = Config::default();
        cfg.serve.sse_keepalive_secs = secs;
        let g: Arc<dyn ChatGenerator> = Arc::new(SlowFirstToken(Duration::from_millis(1600)));
        let resp = post_chat(
            build_router(AppState::new(g, "m", 1, Arc::new(cfg))),
            r#"{"model":"m","messages":[{"role":"user","content":"hi"}],"stream":true}"#,
        )
        .await;
        let bytes = resp.into_body().collect().await.unwrap().to_bytes();
        String::from_utf8(bytes.to_vec()).unwrap()
    }

    /// B137: a stream that goes quiet past the keep-alive interval carries an SSE comment line,
    /// which parsers ignore and idle-timeout proxies count as traffic; `0` sends none. The reply
    /// itself is the same either way.
    #[tokio::test]
    async fn a_quiet_stream_carries_keep_alive_comments_unless_disabled() {
        let comment = |body: &str| body.lines().any(|l| l.starts_with(':'));
        let on = slow_stream_body(1).await;
        assert!(comment(&on), "no keep-alive comment: {on:?}");
        let off = slow_stream_body(0).await;
        assert!(!comment(&off), "keep-alive sent while disabled: {off:?}");
        for body in [&on, &off] {
            assert!(body.contains("\"late\""), "{body:?}");
            assert!(body.contains("[DONE]"), "{body:?}");
        }
        assert_eq!(
            sse_keep_alive(&Config::default()),
            Some(Duration::from_secs(15))
        );
    }

    /// A keep-alive interval too large for axum's timer (`Instant::now() + interval` overflows)
    /// is held to [`MAX_SSE_KEEPALIVE`] rather than panicking the stream.
    #[tokio::test]
    async fn a_huge_keep_alive_interval_is_bounded_not_a_panic() {
        let mut cfg = Config::default();
        cfg.serve.sse_keepalive_secs = u64::MAX;
        assert_eq!(sse_keep_alive(&cfg), Some(MAX_SSE_KEEPALIVE));
        let g: Arc<dyn ChatGenerator> = Arc::new(EchoGen("a"));
        let frames = sse_frames(
            post_chat(
                build_router(AppState::new(g, "m", 1, Arc::new(cfg))),
                r#"{"model":"m","messages":[{"role":"user","content":"hi"}],"stream":true}"#,
            )
            .await,
        )
        .await;
        assert_eq!(
            frames.last().map(String::as_str),
            Some("[DONE]"),
            "{frames:?}"
        );
    }

    /// A request is prepared ONCE — the server hands the prepared state back
    /// through `chat_prepared` and never calls `chat`, streamed or not. A generator that
    /// prepares nothing keeps being served by `chat`.
    #[tokio::test]
    async fn a_request_is_prepared_once_and_generated_from_its_preparation() {
        for stream in [false, true] {
            let g = Arc::new(CountGen {
                tokens: 7,
                ..Default::default()
            });
            let body = format!(
                r#"{{"model":"m","messages":[{{"role":"user","content":"hi"}}],"stream":{stream}}}"#
            );
            let resp = post_chat(router_for(g.clone()), &body).await;
            assert_eq!(resp.status(), StatusCode::OK);
            let _ = resp.into_body().collect().await.unwrap();
            let counts = |c: &AtomicU64| c.load(Ordering::Relaxed);
            assert_eq!(
                (counts(&g.prepares), counts(&g.prepared), counts(&g.chats)),
                (1, 1, 0),
                "stream={stream}"
            );
        }
        let probe = Arc::new(FormatProbe::default());
        let resp = post_chat(
            router_for(probe.clone()),
            r#"{"model":"m","messages":[{"role":"user","content":"hi"}]}"#,
        )
        .await;
        assert_eq!(resp.status(), StatusCode::OK);
        assert_eq!(
            probe.0.lock().unwrap().len(),
            1,
            "a non-preparing generator still chats"
        );
    }

    /// A malformed tool is a `400` naming `tools`, and a named `tool_choice` for a tool not
    /// offered a `400` naming `tool_choice` — both before the generator sees the request.
    #[tokio::test]
    async fn malformed_tools_and_unknown_tool_choices_are_400s_naming_the_field() {
        let probe = Arc::new(FormatProbe::default());
        for (extra, param) in [
            (r#""tools":[{"type":"function","function":{}}]"#, "tools"),
            (r#""tools":{"a":1}"#, "tools"),
            (
                r#""tools":[{"type":"function","function":{"name":"f"}}],
                   "tool_choice":{"type":"function","function":{"name":"g"}}"#,
                "tool_choice",
            ),
        ] {
            let body =
                format!(r#"{{"model":"m","messages":[{{"role":"user","content":"hi"}}],{extra}}}"#);
            let resp = post_chat(router_for(probe.clone()), &body).await;
            assert_eq!(resp.status(), StatusCode::BAD_REQUEST, "{extra}");
            assert_eq!(body_json(resp).await["error"]["param"], param, "{extra}");
        }
        assert!(probe.0.lock().unwrap().is_empty());
    }

    /// B82: `serve.max_body_bytes` is the body limit — a body over it is a `413`, one under it is
    /// served — and a zero from a file means the default rather than refusing everything.
    #[tokio::test]
    async fn the_body_limit_is_configurable() {
        let mut cfg = Config::default();
        cfg.serve.max_body_bytes = 1024;
        let router = build_router(AppState::new(Arc::new(EchoGen("a")), "m", 1, Arc::new(cfg)));
        let body = |n: usize| {
            format!(
                r#"{{"model":"m","messages":[{{"role":"user","content":"{}"}}]}}"#,
                "x".repeat(n)
            )
        };
        let resp = post_chat(router.clone(), &body(2048)).await;
        assert_eq!(resp.status(), StatusCode::PAYLOAD_TOO_LARGE);
        assert_eq!(
            body_json(resp).await["error"]["type"],
            "invalid_request_error"
        );
        assert_eq!(post_chat(router, &body(512)).await.status(), StatusCode::OK);

        let mut zero = Config::default();
        zero.serve.max_body_bytes = 0;
        assert_eq!(max_body_bytes(&zero), 2 << 20);
    }

    /// Counts the preparations running at once and the most there ever were; each takes a while,
    /// so simultaneous requests overlap if nothing bounds them.
    #[derive(Default)]
    struct SlowPrepare {
        running: AtomicU64,
        most: AtomicU64,
        prepares: AtomicU64,
    }
    impl SlowPrepare {
        fn slow_prepare(&self) {
            self.prepares.fetch_add(1, Ordering::Relaxed);
            let now = self.running.fetch_add(1, Ordering::SeqCst) + 1;
            self.most.fetch_max(now, Ordering::SeqCst);
            std::thread::sleep(Duration::from_millis(150));
            self.running.fetch_sub(1, Ordering::SeqCst);
        }
    }
    impl ChatGenerator for SlowPrepare {
        fn status(&self) -> GeneratorStatus {
            cpu_status()
        }

        fn vocab_size(&self) -> usize {
            TEST_VOCAB
        }

        fn prepare(
            &self,
            _messages: &[ChatMessage],
            _tools: Option<&serde_json::Value>,
            _tool_choice: Option<&str>,
            _params: &GenParams,
        ) -> anyhow::Result<Option<PreparedRequest>> {
            self.slow_prepare();
            Ok(None)
        }

        fn prepare_completion(&self, prompt: &str) -> anyhow::Result<Option<(u32, Option<u32>)>> {
            self.slow_prepare();
            Ok(Some((prompt.len() as u32, None)))
        }

        fn complete(
            &self,
            _prompt: &str,
            _params: &GenParams,
            _cancel: &Arc<AtomicBool>,
            on_text: &mut dyn FnMut(&str),
        ) -> anyhow::Result<ChatOutcome> {
            on_text("ok");
            Ok(ChatOutcome {
                finish: Finish::Stop,
                prompt_tokens: 1,
                completion_tokens: 1,
                cached_tokens: 0,
            })
        }

        fn chat(
            &self,
            _messages: &[ChatMessage],
            _tools: Option<&serde_json::Value>,
            _tool_choice: Option<&str>,
            _params: &GenParams,
            _cancel: &Arc<AtomicBool>,
            on_delta: &mut dyn FnMut(Delta),
        ) -> anyhow::Result<ChatOutcome> {
            on_delta(Delta::Content("ok".into()));
            Ok(ChatOutcome {
                finish: Finish::Stop,
                prompt_tokens: 1,
                completion_tokens: 1,
                cached_tokens: 0,
            })
        }
    }

    /// Preparation is admitted per model, as many at once as the model has slots: a burst of
    /// requests never runs more preparations than that, though it does run that many.
    #[tokio::test]
    async fn concurrent_preparations_are_bounded_by_the_slots() {
        let g = Arc::new(SlowPrepare::default());
        let router = build_router(AppState::new(
            g.clone(),
            "m",
            2,
            Arc::new(Config::default()),
        ));
        let body = r#"{"model":"m","messages":[{"role":"user","content":"hi"}]}"#;
        let all = (0..5).map(|_| post_chat(router.clone(), body));
        for resp in futures_util::future::join_all(all).await {
            assert_eq!(resp.status(), StatusCode::OK);
        }
        assert_eq!(g.prepares.load(Ordering::Relaxed), 5);
        assert_eq!(g.most.load(Ordering::SeqCst), 2, "the bound, and no less");
    }

    /// A raw completion's prompt count runs under the same per-model bound as a chat request's
    /// preparation, sharing its permits: a mixed burst never prepares more at once than the model
    /// has slots.
    #[tokio::test]
    async fn completion_preparations_share_the_chat_bound() {
        let g = Arc::new(SlowPrepare::default());
        let router = build_router(AppState::new(
            g.clone(),
            "m",
            2,
            Arc::new(Config::default()),
        ));
        let chat = r#"{"model":"m","messages":[{"role":"user","content":"hi"}]}"#;
        let raw = r#"{"model":"m","prompt":"hi"}"#;
        let all = (0..6).map(|i| {
            let router = router.clone();
            async move {
                let (uri, body) = if i % 2 == 0 {
                    ("/v1/chat/completions", chat)
                } else {
                    ("/v1/completions", raw)
                };
                router
                    .oneshot(
                        Request::builder()
                            .method("POST")
                            .uri(uri)
                            .header("content-type", "application/json")
                            .body(Body::from(body))
                            .unwrap(),
                    )
                    .await
                    .unwrap()
            }
        });
        for resp in futures_util::future::join_all(all).await {
            assert_eq!(resp.status(), StatusCode::OK);
        }
        assert_eq!(g.prepares.load(Ordering::Relaxed), 6);
        assert_eq!(g.most.load(Ordering::SeqCst), 2, "the bound, and no less");
    }

    /// A request waiting to be prepared that the client abandons gives its place back: it is never
    /// prepared, and the permits are all there afterwards.
    #[tokio::test]
    async fn an_abandoned_wait_for_preparation_is_cancelled() {
        let g = Arc::new(SlowPrepare::default());
        let state = AppState::new(g.clone(), "m", 1, Arc::new(Config::default()));
        let prepares = state.models[0].prepares.clone();
        let held = prepares.clone().acquire_owned().await.unwrap();
        let waited = tokio::time::timeout(
            Duration::from_millis(200),
            post_chat(
                build_router(state),
                r#"{"model":"m","messages":[{"role":"user","content":"hi"}]}"#,
            ),
        )
        .await;
        assert!(waited.is_err(), "the request must still be waiting");
        drop(held);
        assert_eq!(prepares.available_permits(), 1);
        assert_eq!(g.prepares.load(Ordering::Relaxed), 0);
    }
}
