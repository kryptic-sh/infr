//! The contract between the server and a generation backend.

use std::sync::{Arc, atomic::AtomicBool};

use infr_chat::{ChatMessage, Delta, ToolChoice};

use crate::{GenParams, GeneratorStatus, ParamError};

/// Why generation ended — the OpenAI `finish_reason`. The generator reports it; the handlers
/// serialize it (a tool call still overrides to [`Finish::ToolCalls`] at the wire layer).
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub enum Finish {
    /// The model ended the reply itself.
    #[default]
    Stop,
    /// One of the request's stop sequences ended it: the one at this index of
    /// [`GenParams::stop`], from which the request's empty strings are already dropped.
    StopSequence(usize),
    /// The `max_tokens` / `max_completion_tokens` budget was exhausted, the request's
    /// deadline passed, or the server was stopped while the reply was generated.
    Length,
    /// The context had no room for more, before the budget was used.
    ContextFull,
    /// A tool call was emitted.
    ToolCalls,
}

impl Finish {
    /// The spelling `finish_reason` carries on the wire.
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Stop | Self::StopSequence(_) => "stop",
            Self::Length | Self::ContextFull => "length",
            Self::ToolCalls => "tool_calls",
        }
    }

    /// The reason to report when the request's deadline passed during the generation. A matched
    /// stop sequence and a full context ended the reply by themselves and stay; anything else was
    /// cut short, which a generator cannot tell from a stop of its own.
    pub(crate) fn after_deadline(self) -> Self {
        match self {
            Self::StopSequence(_) | Self::ContextFull => self,
            Self::Stop | Self::Length | Self::ToolCalls => Self::Length,
        }
    }
}

/// Generation backend the server drives — it never knows the model/GPU underneath. Implemented by
/// the CLI's per-arch adapters (`infr-cli`'s `ParallelGenerator` over `infr_llama::ParallelSeam`
/// for the Vulkan seam; `SeamGenerator` wraps any `infr_llama::ChatModel` for the rest, including
/// `DiffusionGemmaChat` — see `docs/models/diffusion-gemma.md`).
///
/// [`GenParams`] carries the request's PER-REQUEST sampling config (temperature/top_p/top_k/seed/
/// penalties/stop/max_tokens). Every field is an `Option` whose `None` means "inherit the process
/// default" — so a request that sends nothing generates with the process defaults.
///
/// **`&self`, `Send + Sync`.** This is the whole concurrency contract: the server calls `chat` from
/// N request tasks at once and the generator is responsible for its own slot allocation and GPU
/// turn-taking. A `&mut self` behind a lock held for a whole generation would make each request
/// wait for the one before. An implementation that genuinely cannot run concurrently (CPU / Metal /
/// diffusion today) keeps an internal `Mutex` and is served with `--parallel 1`, which is honest
/// rather than silently serialising a server the user asked to parallelise.
pub trait ChatGenerator: Send + Sync {
    /// Run one chat turn.
    ///
    /// * `tools` is the request's `tools` array as a borrowed [`serde_json::Value`] — passed by
    ///   reference so the generator parses the ONE it was already given instead of a
    ///   `Value`→string→`Value` round-trip. These are the tools the reply may call; the prompt
    ///   lists [`GenParams::prompt_tools`] of them.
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
        tool_choice: Option<&ToolChoice>,
        params: &GenParams,
        cancel: &Arc<AtomicBool>,
        on_delta: &mut dyn FnMut(Delta),
    ) -> anyhow::Result<ChatOutcome>;

    /// Continue `prompt` as raw text — no chat template, no reasoning/tool splitting — streaming
    /// the decoded pieces to `on_text`. Backs `/v1/completions`; `cancel` and the return value
    /// behave as in [`chat`](Self::chat). A prompt that comes to no tokens should fail with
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

    /// Ready a raw completion `prompt` before it waits for a slot (tokenize it once, count its
    /// tokens, and carry whatever state generation needs in [`PreparedRequest`]), so an over-long
    /// or empty prompt is refused instead of queued and generation does not re-tokenize it.
    /// `None`, the default, for a backend that cannot prepare a raw prompt without generating it —
    /// its generator still reports an overflow or empty prompt, and the server answers that as the
    /// same `400`.
    fn prepare_completion(&self, _prompt: &str) -> anyhow::Result<Option<PreparedRequest>> {
        Ok(None)
    }

    /// [`complete`](Self::complete) with per-token log probabilities. Default: refuse a request
    /// that asked for them rather than return text without the promised data; backends that support
    /// the dense seam override it. `on_text` still receives the generated text.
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

    /// Run a raw completion [`prepare_completion`](Self::prepare_completion) readied, with the
    /// same `prompt` it was prepared from. A generator that implements `prepare_completion`
    /// implements this too so it does not tokenize `prompt` a second time; the default ignores
    /// `prepared` and calls [`complete_with_logprobs`](Self::complete_with_logprobs).
    fn complete_prepared(
        &self,
        prepared: PreparedRequest,
        prompt: &str,
        params: &GenParams,
        cancel: &Arc<AtomicBool>,
        on_text: &mut dyn FnMut(&str),
        on_logprob: &mut dyn FnMut(infr_chat::TokenLogprob),
    ) -> anyhow::Result<ChatOutcome> {
        drop(prepared);
        self.complete_with_logprobs(prompt, params, cancel, on_text, on_logprob)
    }

    /// Where this generator runs and how much room it has, read fresh on each call, for
    /// `GET /status` and the device gauges in `/metrics`. Report `None` for what the backend cannot
    /// see rather than a placeholder. It must not wait on a generation: both routes call it while
    /// requests are running.
    fn status(&self) -> GeneratorStatus;

    /// The tokens one request may use, prompt and reply together: what is left of a slot's
    /// context after every clamp, the bound an over-long prompt is refused against. `None`,
    /// the default, where it is not known. Must not wait on a generation.
    fn context_length(&self) -> Option<usize> {
        None
    }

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
    /// `Ok(None)`, prepares nothing, and the server calls [`chat`](Self::chat).
    fn prepare(
        &self,
        _messages: &[ChatMessage],
        _tools: Option<&serde_json::Value>,
        _tool_choice: Option<&ToolChoice>,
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
        tool_choice: Option<&ToolChoice>,
        params: &GenParams,
        cancel: &Arc<AtomicBool>,
        on_delta: &mut dyn FnMut(Delta),
    ) -> anyhow::Result<ChatOutcome> {
        drop(prepared);
        self.chat(messages, tools, tool_choice, params, cancel, on_delta)
    }

    /// Whether this generator supports sequence embeddings (`POST /v1/embeddings`).
    fn supports_embeddings(&self) -> bool {
        false
    }

    /// Hidden embedding width (`n_embd`) when known without waiting on a generation.
    fn embedding_dim(&self) -> Option<usize> {
        None
    }

    /// Ready an embedding request before it waits for a slot (validate backend/model support,
    /// `dimensions`, and token counts), returning `Ok(None)` when the backend defers to
    /// [`Self::embed`].
    fn prepare_embeddings(
        &self,
        _inputs: &[EmbeddingInput],
        _dimensions: Option<usize>,
    ) -> anyhow::Result<Option<PreparedRequest>> {
        Ok(None)
    }

    /// Compute L2-normalized sequence embeddings for `inputs`, optionally truncated to Matryoshka
    /// `dimensions`.
    fn embed(
        &self,
        _inputs: &[EmbeddingInput],
        _dimensions: Option<usize>,
        _params: &GenParams,
        _cancel: &Arc<AtomicBool>,
    ) -> anyhow::Result<EmbeddingOutcome> {
        Err(ParamError {
            param: "model",
            message: "this model does not support embeddings".into(),
        }
        .into())
    }

    /// Run an embedding request readied by [`prepare_embeddings`](Self::prepare_embeddings).
    fn embed_prepared(
        &self,
        prepared: PreparedRequest,
        inputs: &[EmbeddingInput],
        dimensions: Option<usize>,
        params: &GenParams,
        cancel: &Arc<AtomicBool>,
    ) -> anyhow::Result<EmbeddingOutcome> {
        drop(prepared);
        self.embed(inputs, dimensions, params, cancel)
    }
}

/// One item of an embedding request: raw text or pre-tokenized token IDs.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum EmbeddingInput {
    Text(String),
    Tokens(Vec<u32>),
}

/// One computed embedding vector (L2-normalized, optionally truncated to `dimensions`).
#[derive(Debug, Clone, PartialEq)]
pub struct EmbeddingVector {
    pub index: usize,
    pub vector: Vec<f32>,
}

/// Output of [`ChatGenerator::embed`] / [`ChatGenerator::embed_prepared`].
#[derive(Debug, Clone, PartialEq)]
pub struct EmbeddingOutcome {
    pub vectors: Vec<EmbeddingVector>,
    pub prompt_tokens: u32,
    pub cached_tokens: u32,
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
    /// The request fields preparation left out, which the server logs.
    pub(crate) ignored_fields: Vec<&'static str>,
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
            ignored_fields: Vec::new(),
            state: Box::new(state),
        }
    }

    /// The same request, prepared without the request's values of `fields`, which the model
    /// cannot follow (see [`GenParams::messages_api`]). The server logs that once for each model
    /// and field.
    #[must_use]
    pub fn ignoring(mut self, fields: Vec<&'static str>) -> Self {
        self.ignored_fields = fields;
        self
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
pub fn generate(
    engine: &dyn ChatGenerator,
    prepared: Option<PreparedRequest>,
    messages: &[ChatMessage],
    tools: Option<&serde_json::Value>,
    tool_choice: Option<&ToolChoice>,
    params: &GenParams,
    cancel: &Arc<AtomicBool>,
    on_delta: &mut dyn FnMut(Delta),
) -> anyhow::Result<ChatOutcome> {
    match prepared {
        Some(p) => engine.chat_prepared(p, messages, tools, tool_choice, params, cancel, on_delta),
        None => engine.chat(messages, tools, tool_choice, params, cancel, on_delta),
    }
}

/// One raw completion on `engine`: through [`ChatGenerator::complete_prepared`] when the request
/// was prepared, else [`ChatGenerator::complete_with_logprobs`].
pub fn complete(
    engine: &dyn ChatGenerator,
    prepared: Option<PreparedRequest>,
    prompt: &str,
    params: &GenParams,
    cancel: &Arc<AtomicBool>,
    on_text: &mut dyn FnMut(&str),
    on_logprob: &mut dyn FnMut(infr_chat::TokenLogprob),
) -> anyhow::Result<ChatOutcome> {
    match prepared {
        Some(p) => engine.complete_prepared(p, prompt, params, cancel, on_text, on_logprob),
        None => engine.complete_with_logprobs(prompt, params, cancel, on_text, on_logprob),
    }
}

/// What one [`ChatGenerator::chat`] call produced: why it ended, plus the real token counts the
/// handler needs for a truthful `usage` block (`total = prompt + completion`). Counts are what the
/// generator actually tokenized/emitted — never a `content.len()/4` estimate.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct ChatOutcome {
    pub finish: Finish,
    /// The WHOLE prompt, including any part served from a KV prefix cache — OpenAI's
    /// `usage.prompt_tokens`, which clients budget context and cost from.
    pub prompt_tokens: u32,
    pub completion_tokens: u32,
    /// How many of `prompt_tokens` were reused from a KV prefix cache rather than prefilled
    /// (`usage.prompt_tokens_details.cached_tokens`). `0` for a generator with no prefix cache.
    pub cached_tokens: u32,
    /// How many of `completion_tokens` were inside the reply's reasoning, its opening and
    /// closing markers left out (`usage.completion_tokens_details.reasoning_tokens`). The tokens
    /// of a stop sequence that fired inside the reasoning count. `0` for a reply without
    /// reasoning, and for raw completions.
    pub reasoning_tokens: u32,
    /// When the first token was generated, which ends the time to first token. `None` from a
    /// generator that does not say, for which the first piece of reply ends it.
    pub first_token: Option<FirstToken>,
}

/// When a generation's first token came.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum FirstToken {
    /// When it was generated: the time after it is the decode's.
    Alone(std::time::Instant),
    /// When the block of tokens holding it was generated, as diffusion models generate: how long
    /// the decode of those tokens took is not known.
    InBlock(std::time::Instant),
}

impl FirstToken {
    /// When the first token was there.
    pub fn at(self) -> std::time::Instant {
        match self {
            Self::Alone(at) | Self::InBlock(at) => at,
        }
    }
}

/// The request's prompt does not fit the model's context. A [`ChatGenerator`] returns it (as the
/// `anyhow` error) so the server can answer `400` with OpenAI's `context_length_exceeded` code:
/// OpenAI clients retry a `5xx` unchanged, but treat this code as final and shorten the
/// conversation instead. It holds the counts that did not fit; its `Display` is what an OpenAI
/// client is told.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ContextLengthExceeded {
    /// The request field the prompt came from: `messages` on the chat route, `prompt` on
    /// `/v1/completions`.
    pub input: String,
    /// The most tokens a request may use.
    pub maximum: usize,
    /// The whole prompt's tokens.
    pub prompt_tokens: usize,
    /// The room the reply was given, when the prompt fits but not along with it.
    pub reply: Option<RequestedReply>,
}

/// The reply's part of a request that did not fit.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct RequestedReply {
    /// The tokens the reply was given room for.
    pub tokens: usize,
    /// Whether the client can lower it: a budget it never chose, or one of zero, is nothing it
    /// can lower.
    pub can_lower: bool,
}

impl ContextLengthExceeded {
    /// A prompt of `prompt_tokens` that is longer than `context_length`. `input` names the
    /// request field the prompt came from.
    pub fn prompt_too_long(input: &str, context_length: usize, prompt_tokens: usize) -> Self {
        Self {
            input: input.into(),
            maximum: context_length,
            prompt_tokens,
            reply: None,
        }
    }

    /// A prompt of `prompt_tokens` that fits, but not with the `reply_tokens` the reply was given
    /// room for. `can_lower_reply` is as for [`RequestedReply::can_lower`], and `input` as for
    /// [`Self::prompt_too_long`].
    pub fn reply_too_long(
        input: &str,
        context_length: usize,
        prompt_tokens: usize,
        reply_tokens: usize,
        can_lower_reply: bool,
    ) -> Self {
        Self {
            reply: Some(RequestedReply {
                tokens: reply_tokens,
                can_lower: can_lower_reply,
            }),
            ..Self::prompt_too_long(input, context_length, prompt_tokens)
        }
    }
}

impl std::error::Error for ContextLengthExceeded {}
