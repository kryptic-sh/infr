//! One served reply: preparation, constraints, streaming and its finish reason.

use super::stops::ReplyStops;
use super::*;

/// Map the validated request params onto the seam's per-request sampling scope. An ABSENT request
/// field stays `None`/neutral, so the decode loop keeps inheriting the CLI's `INFR_TEMP` /
/// `INFR_TOP_K` / `INFR_TOP_P` defaults for it — only an EXPLICIT field overrides.
pub(super) fn request_sampling(
    p: &infr_server::GenParams,
) -> infr_llama::sampling::RequestSampling {
    let defaults = infr_llama::sampling::RequestSampling::default();
    infr_llama::sampling::RequestSampling {
        temp: p.temperature,
        top_k: p.top_k,
        top_p: p.top_p,
        seed: p.seed,
        presence_penalty: p.presence_penalty.unwrap_or(defaults.presence_penalty),
        frequency_penalty: p.frequency_penalty.unwrap_or(defaults.frequency_penalty),
        repeat_penalty: p.repeat_penalty.unwrap_or(defaults.repeat_penalty),
        repeat_last_n: p.repeat_last_n.unwrap_or(defaults.repeat_last_n),
        min_p: p.min_p,
        logit_bias: p.logit_bias.clone(),
        logprobs: p.logprobs.then_some(p.top_logprobs),
    }
}

/// The raw prompt as generation will see it (BOS included), in tokens, and the model's prompt
/// budget — what lets the server refuse an over-long completion before it queues for a slot.
pub(super) fn count_completion_tokens(
    be: &dyn GenBackend,
    prompt: &str,
) -> anyhow::Result<(u32, Option<u32>)> {
    let renderer = be.renderer();
    let n = renderer.count_tokens(&renderer.with_bos(prompt))?;
    let saturate = |n: usize| u32::try_from(n).unwrap_or(u32::MAX);
    Ok((saturate(n), be.max_prompt_tokens().map(saturate)))
}

/// The `/v1/completions` body shared by every serve backend: the raw prompt (plus BOS when the model
/// wants one) is continued as plain text, with stop sequences applied to the decoded stream.
pub(super) fn run_completion(
    be: &dyn GenBackend,
    prompt: &str,
    params: &infr_server::GenParams,
    cancel: &Arc<std::sync::atomic::AtomicBool>,
    on_text: &mut dyn FnMut(&str),
    mut on_logprob: Option<&mut dyn FnMut(infr_chat::TokenLogprob)>,
) -> anyhow::Result<infr_server::ChatOutcome> {
    be.weights().check()?;
    let prompt = be.renderer().with_bos(prompt);
    // No text and no BOS is no tokens: the request's fault, not the engine failure it would be.
    if prompt.is_empty() {
        return Err(infr_server::ParamError::empty_prompt().into());
    }
    let max_new = params
        .max_tokens
        .map_or_else(|| be.max_new_default(), |v| v as usize);
    let req = be
        .request_ctx(request_sampling(params))
        .with_tenant(params.tenant)
        .with_tail_flush(!params.stream)
        .with_cancel(cancel.clone());
    let mut stops = infr_server::LogprobStops::new(stop_sequences(params));
    let mut send = |out: Vec<infr_server::TokenText>| {
        for run in out {
            if let Some(cb) = on_logprob.as_mut() {
                for lp in run.logprobs {
                    cb(lp);
                }
            }
            if !run.text.is_empty() {
                on_text(&run.text);
            }
        }
    };
    let stats = be
        .generate(&prompt, max_new, None, &req, &mut |piece: &str| {
            // A completion is raw text: no control token shows in it, a marker included.
            let piece = infr_chat::strip_markers(piece);
            send(stops.push(&piece, piece_logprobs(be, &req)));
            if stops.hit() {
                req.abort();
            }
        })
        .map_err(|e| {
            // The request's own fault reaches the server as its typed 400: an over-long prompt,
            // or a sampling field this backend refuses.
            context_length_exceeded(&e, "prompt", params.max_tokens.is_some())
                .or_else(|| unsupported_sampling(&e))
                .unwrap_or(e)
        })?;
    send(stops.flush());
    // `finish_reason`/`chat_outcome`, not a copy: `ctx_full` and `natural_stop` decide `length`
    // versus `stop`, and `prompt_tokens` is the WHOLE prompt, cached part included.
    let stop = stop_index(params, stops.matched());
    Ok(chat_outcome(
        finish_reason(stop, &stats, max_new, &req),
        &stats,
        &req,
    ))
}

/// Tool-call parsing is enabled only when the request offers at least one tool and has not
/// explicitly disabled calls with `tool_choice: "none"`.
pub(super) fn tool_parsing_allowed(
    tools: Option<&serde_json::Value>,
    tool_choice: Option<&infr_chat::ToolChoice>,
) -> bool {
    tools
        .and_then(serde_json::Value::as_array)
        .is_some_and(|tools| !tools.is_empty())
        && !matches!(tool_choice, Some(infr_chat::ToolChoice::None))
}

/// A generation that failed under a forced tool call. Its text is the failure's outermost message
/// under this prefix and its causes are the failure's own; the server logs the two together and
/// answers neither. The failure itself is left out of the chain, where it would repeat that
/// message.
#[derive(Debug)]
struct ForcedCallFailed(anyhow::Error);

impl std::fmt::Display for ForcedCallFailed {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "forced tool call failed: {}", self.0)
    }
}

impl std::error::Error for ForcedCallFailed {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        self.0.source()
    }
}

/// The request's stop sequences without marker characters: no client stops on a control token.
fn stop_sequences(params: &infr_server::GenParams) -> Vec<String> {
    params
        .stop
        .iter()
        .map(|s| infr_chat::strip_markers(s).into_owned())
        .filter(|s| !s.is_empty())
        .collect()
}

/// Where `matched`, one of [`stop_sequences`], stands in the request's own stop sequences.
fn stop_index(params: &infr_server::GenParams, matched: Option<&str>) -> Option<usize> {
    let matched = matched?;
    params
        .stop
        .iter()
        .position(|s| infr_chat::strip_markers(s) == matched)
}

/// Where each generated token's text ends in the text the reply's reader was given, which is what
/// [`infr_chat::ChatStream::reasoning_tokens`] reads.
#[derive(Default)]
struct TokenEnds {
    ends: Vec<usize>,
    /// The text given so far, in bytes.
    given: usize,
}

impl TokenEnds {
    /// The tokens that completed the next `given` bytes, each with the bytes it completed. Those
    /// may be more than `given`, where a marker was left out of the text.
    fn note(&mut self, tokens: Vec<usize>, given: usize) {
        let limit = self.given + given;
        let mut end = self.given;
        for bytes in tokens {
            end = limit.min(end + bytes);
            self.ends.push(end);
        }
        self.given = limit;
    }

    /// Forgets the tokens that begin at or past `at`: a block is told whole, so it can hold
    /// tokens past the stop sequence that ended the reply.
    fn cut(&mut self, at: usize) {
        let kept = self.ends.partition_point(|&end| end < at) + 1;
        self.ends.truncate(kept);
    }
}

/// `piece` as the reply's reader and stop sequences see it: a model whose format reads no marker
/// has none in its reply.
fn reply_piece(format: infr_chat::OutputFormat, piece: &str) -> std::borrow::Cow<'_, str> {
    match format {
        infr_chat::OutputFormat::Mistral { .. } => piece.into(),
        infr_chat::OutputFormat::Tagged => infr_chat::strip_markers(piece),
    }
}

/// The `(name, arguments JSON)` of the call a reply forced under `format` holds, `body` being what
/// followed [`infr_chat::OutputFormat::call_primer`]; `None` when it holds no complete call.
fn forced_call(
    format: infr_chat::OutputFormat,
    body: &str,
    declared: &infr_chat::ToolSchemas,
) -> Option<(String, String)> {
    match format {
        infr_chat::OutputFormat::Tagged => forced_tool_call(body),
        infr_chat::OutputFormat::Mistral { .. } => {
            let reply = format!("{}{body}", format.call_opener());
            let (_, calls) = format.parse_calls(&reply, declared);
            let call = calls.into_iter().next()?;
            Some((call.name, serde_json::to_string(&call.arguments).ok()?))
        }
    }
}

/// The `(name, arguments JSON)` of a grammar-forced tool call body, or `None` when the body is not
/// a JSON object with a string `name` — a constrained decode cut short by `max_tokens` or an abort,
/// which `run_prepared` answers as `length` rather than an error.
/// Absent `arguments` mean an empty object.
pub(super) fn forced_tool_call(body: &str) -> Option<(String, String)> {
    let body = body.trim().trim_end_matches("</tool_call>").trim();
    let val: serde_json::Value = serde_json::from_str(body).ok()?;
    let name = val.get("name")?.as_str()?.to_string();
    let arguments = val
        .get("arguments")
        .cloned()
        .unwrap_or(serde_json::json!({}));
    Some((name, serde_json::to_string(&arguments).ok()?))
}

/// The entries of the tokens that produced the piece the decode loop is handing over: every one
/// it queued since the previous piece (each token's entry is queued before its text is decoded,
/// and a token that completes no text yet adds no piece of its own), resolved against the
/// tokenizer. A special token the stream leaves out has no text in the reply, so its entry is
/// dropped rather than attached to text it did not produce.
fn piece_logprobs(
    be: &dyn GenBackend,
    req: &infr_llama::sampling::RequestCtx,
) -> Vec<infr_chat::TokenLogprob> {
    req.take_logprobs()
        .into_iter()
        .filter(|lp| !be.token_hidden(lp.token))
        .map(|lp| resolve_logprob(be, lp))
        .collect()
}

/// Fill one token's `text`/`bytes` (and its alternatives') from the backend's tokenizer.
fn resolve_logprob(
    be: &dyn GenBackend,
    mut lp: infr_chat::TokenLogprob,
) -> infr_chat::TokenLogprob {
    if let Some((text, bytes)) = be.token_text(lp.token) {
        lp.text = text;
        lp.bytes = bytes;
    }
    for alt in &mut lp.top {
        if let Some((text, bytes)) = be.token_text(alt.token) {
            alt.text = text;
            alt.bytes = bytes;
        }
    }
    lp
}

/// How one request's reply is generated, decided from the request before anything runs.
pub(super) enum Plan {
    /// A forced `tool_choice`: the prompt is primed with the format's call opener and the call body
    /// is grammar-constrained. Wins over `response_format` — the reply is a call, not content.
    ForcedTool(infr_llama::grammar::Constraint),
    /// `response_format`: the whole reply is grammar-constrained JSON — or tool calls, when `tools`
    /// are offered and callable (`calls`, their declared schemas), as OpenAI allows under
    /// `tool_choice: "auto"`.
    Json {
        constraint: infr_llama::grammar::Constraint,
        calls: Option<infr_chat::ToolSchemas>,
    },
    /// Free text through the reasoning/content/tool-call splitter, parsing tool calls against
    /// `tools`, the declared schemas, when tools are offered and callable (`None` otherwise).
    Free {
        tools: Option<infr_chat::ToolSchemas>,
        /// The prompt was rendered with reasoning on: the splitter reads a `<think>` as such.
        thinking: bool,
    },
}

/// A request ready to generate: its prompt, exactly as generation will see it, and how its reply
/// is generated. Built once per request — by [`prepare_for_server`] before the request queues, or
/// by [`run_chat`] for a caller that did not prepare — and consumed by [`run_prepared`].
pub(super) struct Prepared {
    pub(super) prompt: String,
    pub(super) plan: Plan,
    /// How the model writes its tool calls, for reading the reply.
    call_format: infr_chat::OutputFormat,
    /// The request's declared tools, which a forced call's name is read against.
    declared: infr_chat::ToolSchemas,
    /// The request fields left out of the prompt, which the model cannot follow.
    pub(super) ignored_fields: Vec<&'static str>,
}

/// Render the request's prompt and build the constraint it needs.
///
/// A request the backend cannot constrain, or whose schema the grammar engine rejects, fails with a
/// [`infr_server::ParamError`] — a `400` naming the field at fault — never an unconstrained reply.
///
/// `response_format` renders with thinking OFF: its grammar constrains the whole reply to JSON, and
/// the reasoning markers are the model's own special tokens, which that grammar does not model. A
/// forced `tool_choice` renders the same way, because its prompt ends in the format's call opener
/// ([`infr_chat::OutputFormat::call_primer`]): with thinking on, a template that prefills `<think>`
/// would leave the call inside an unclosed reasoning block. Both arms therefore drop reasoning.
/// llama.cpp's server instead lets the model reason first and constrains only what follows, through
/// a per-template reasoning parser this crate does not have; reason-first was not taken here.
pub(super) fn prepare(
    be: &dyn GenBackend,
    messages: &[infr_chat::ChatMessage],
    tools: Option<&serde_json::Value>,
    tool_choice: Option<&infr_chat::ToolChoice>,
    params: &infr_server::GenParams,
) -> anyhow::Result<Prepared> {
    let need_constraint = |param: &'static str| -> anyhow::Result<()> {
        if be.can_constrain() {
            return Ok(());
        }
        Err(infr_server::ParamError {
            param,
            message: format!(
                "{param} needs grammar-constrained generation, which this model's backend does \
                 not support"
            ),
        }
        .into())
    };
    let call_format = be.renderer().output_format();
    // What the prompt lists. Every other use of `tools` is of all the reply may call.
    let listed = params.prompt_tools(tools);
    let listed = listed.as_deref();
    let declared = || {
        tools.map_or_else(
            infr_chat::ToolSchemas::default,
            infr_chat::ToolSchemas::from_tools,
        )
    };
    let forced = infr_llama::grammar::forces_tool_call(tools, tool_choice);
    // Folded here, once, so that every render below is of the same history.
    let folded;
    let messages = if params.messages_api
        && messages.iter().skip(1).any(|m| m.role == "system")
        && be.renderer().takes_later_system() == Some(false)
    {
        folded = infr_chat::fold_system_messages(messages);
        &folded[..]
    } else {
        messages
    };
    // What the request asks of the reasoning is checked whatever the reply is held to, though
    // only a free reply reasons.
    let thinking::Resolved {
        mut thinking,
        mut ignored_fields,
    } = match params.thinking {
        Some(ask) => {
            let free = !forced && params.response_format.is_none();
            let beside = params.thinking_beside_effort;
            thinking::resolve(be.renderer(), ask, free, params.messages_api, beside)?
        }
        None => thinking::Resolved::default(),
    };
    // Each constraint is checked for first and compiled second: a backend that cannot apply one
    // is refused before any grammar is built for it.
    if forced {
        need_constraint("tool_choice")?;
    }
    if let Some(constraint) = be
        .renderer()
        .tool_constraint(tools, tool_choice)
        .map_err(|e| grammar_rejected(e, "tools"))?
    {
        refuse_logprobs_with(params, "tool_choice")?;
        let prompt = be
            .renderer()
            .render_no_think(messages, listed)
            .map_err(template_refused)?;
        return Ok(Prepared {
            prompt: format!("{prompt}{}", call_format.call_primer()),
            plan: Plan::ForcedTool(constraint),
            call_format,
            declared: declared(),
            ignored_fields,
        });
    }
    let calls = tools
        .filter(|_| tool_parsing_allowed(tools, tool_choice))
        .map(infr_chat::ToolSchemas::from_tools);
    let Some(format) = &params.response_format else {
        let renderer = be.renderer();
        let render = |thinking| match thinking {
            Some(thinking) => renderer.render_as(messages, listed, thinking),
            None => renderer.render(messages, listed),
        };
        let prompt = if params.messages_api {
            let thinks = infr_chat::thinking_enabled(renderer.engine_cfg());
            let support = || renderer.thinking_support();
            let (prompt, kept) = render_without_what_fails(render, thinking, thinks, support)?;
            if let Some(ask) = params.thinking.filter(|_| kept != thinking) {
                // Without a level left, `thinking` is left out with the effort.
                let beside = kept.is_none() && params.thinking_beside_effort;
                let other = beside.then_some(thinking::THINKING_FIELD);
                for field in std::iter::once(ask.field).chain(other) {
                    if !ignored_fields.contains(&field) {
                        ignored_fields.push(field);
                    }
                }
            }
            thinking = kept;
            prompt
        } else {
            render(thinking).map_err(|e| {
                let ask = params.thinking;
                level_or_messages_refused(renderer, messages, listed, ask, e)
            })?
        };
        let thinking = thinking.map_or_else(
            || infr_chat::thinking_enabled(renderer.engine_cfg()),
            |t| t != infr_chat::Thinking::Off,
        );
        return Ok(Prepared {
            prompt,
            plan: Plan::Free {
                tools: calls,
                thinking,
            },
            call_format,
            declared: Default::default(),
            ignored_fields,
        });
    };
    need_constraint("response_format")?;
    refuse_logprobs_with(params, "response_format")?;
    let constraint = be
        .renderer()
        .response_constraint(&format.schema(), tools.filter(|_| calls.is_some()))
        .map_err(|e| grammar_rejected(e, "response_format"))?;
    Ok(Prepared {
        prompt: be
            .renderer()
            .render_no_think(messages, listed)
            .map_err(template_refused)?,
        plan: Plan::Json { constraint, calls },
        call_format,
        declared: Default::default(),
        ignored_fields,
    })
}

/// A grammar-constrained reply is generated through the constrained decode, which has no logprob
/// tap: a request that asked for them is refused here, naming `logprobs`, rather than answered with
/// an empty `logprobs` object it did not ask for.
fn refuse_logprobs_with(
    params: &infr_server::GenParams,
    param: &'static str,
) -> anyhow::Result<()> {
    if !params.logprobs {
        return Ok(());
    }
    Err(infr_server::ParamError {
        param: "logprobs",
        message: format!("logprobs is not supported with {param}"),
    }
    .into())
}

/// The message the template raised, where `e` is its `raise_exception`.
fn raised(e: &anyhow::Error) -> Option<&str> {
    e.downcast_ref::<infr_chat::TemplateError>()
        .and_then(infr_chat::TemplateError::raised)
}

/// A chat template that refused the messages (`raise_exception`: roles that do not alternate, a
/// system message it forbids) as the [`infr_server::ParamError`] naming `messages`, with the
/// template's own message where that is fit to send; any other error as is.
fn template_refused(e: anyhow::Error) -> anyhow::Error {
    match raised(&e) {
        Some(message) => infr_server::ParamError {
            param: "messages",
            message: thinking::with_what_it_says("the chat template refused the messages", message),
        }
        .into(),
        None => e,
    }
}

/// [`template_refused`] of a render that was asked for a level: where the template renders the
/// same messages without it, the level is what it refused. The probe does not see a level read
/// only with tools or on a later turn.
fn level_or_messages_refused(
    renderer: &infr_llama::chat::OaiRenderer,
    messages: &[infr_chat::ChatMessage],
    tools: Option<&serde_json::Value>,
    ask: Option<infr_server::ThinkingAsk>,
    e: anyhow::Error,
) -> anyhow::Error {
    let Some(infr_server::ThinkingAsk {
        thinking: infr_chat::Thinking::On {
            effort: Some(effort),
        },
        field,
    }) = ask
    else {
        return template_refused(e);
    };
    let Some(message) = raised(&e) else {
        return e;
    };
    let without = infr_chat::Thinking::On { effort: None };
    match renderer.render_as(messages, tools, without) {
        Ok(_) => infr_server::ParamError {
            param: field,
            message: thinking::template_refused_level(field, effort, message),
        }
        .into(),
        Err(e) => template_refused(e),
    }
}

/// Whether `e` is an error of the template's own, which the same render would meet again.
fn is_template_error(e: &anyhow::Error) -> bool {
    matches!(
        e.downcast_ref::<infr_chat::TemplateError>(),
        Some(infr_chat::TemplateError::Render(e)) if !e.is_transient()
    )
}

/// The Messages route's render of a free reply's prompt, with `thinking` asked of `render`.
/// Where the template fails on that and renders the same messages without it, they are rendered
/// so: the level alone left out first, then all that was asked. Returns the prompt and what it
/// still asks.
///
/// `thinks` is what a render that asks nothing tells the template (`sampling.think`), and
/// `support` is what the template does with the variables: together they say when such a render
/// would repeat one that failed.
///
/// # Errors
///
/// As [`template_refused`] words the last failure. A render that got no answer is the last one.
pub(super) fn render_without_what_fails(
    mut render: impl FnMut(Option<infr_chat::Thinking>) -> anyhow::Result<String>,
    thinking: Option<infr_chat::Thinking>,
    thinks: bool,
    support: impl FnOnce() -> Option<std::sync::Arc<infr_chat::ThinkingSupport>>,
) -> anyhow::Result<(String, Option<infr_chat::Thinking>)> {
    let mut e = match render(thinking) {
        Ok(prompt) => return Ok((prompt, thinking)),
        Err(e) => e,
    };
    let Some(mut tried) = thinking.filter(|_| is_template_error(&e)) else {
        return Err(template_refused(e));
    };
    if matches!(tried, infr_chat::Thinking::On { effort: Some(_) }) {
        tried = infr_chat::Thinking::On { effort: None };
        match render(Some(tried)) {
            Ok(prompt) => return Ok((prompt, Some(tried))),
            Err(bare) => e = bare,
        }
    }
    let plain = infr_chat::ThinkingVars::flag(thinks);
    if !is_template_error(&e) || tried.vars(support().as_deref()) == plain {
        return Err(template_refused(e));
    }
    let prompt = render(None).map_err(template_refused)?;
    Ok((prompt, None))
}

/// A grammar the engine refused, as the [`infr_server::ParamError`] naming the request field at
/// fault — `tools` when a tool's schema is, else `param`; any other error as is.
fn grammar_rejected(e: anyhow::Error, param: &'static str) -> anyhow::Error {
    match e.downcast_ref::<infr_llama::grammar::GrammarRejected>() {
        Some(r) => {
            let param = if r.in_tools { "tools" } else { param };
            infr_server::ParamError {
                param,
                message: format!("{param} cannot be enforced: {r}"),
            }
            .into()
        }
        None => e,
    }
}

/// [`infr_server::ChatGenerator::prepare`] for every serve backend: the request [`prepare`]d once,
/// its prompt counted against the backend's limit, carried to
/// [`infr_server::ChatGenerator::chat_prepared`] so generation renders and builds nothing again.
///
/// The prompt is still tokenized twice — here to count it, and inside the backend, whose
/// `generate` takes text. Handing the ids through would take a token-input path on every backend
/// behind `GenBackend::generate`; a request that is not prepared tokenizes once.
pub(super) fn prepare_for_server(
    be: &dyn GenBackend,
    messages: &[infr_chat::ChatMessage],
    tools: Option<&serde_json::Value>,
    tool_choice: Option<&infr_chat::ToolChoice>,
    params: &infr_server::GenParams,
) -> anyhow::Result<infr_server::PreparedRequest> {
    let prepared = prepare(be, messages, tools, tool_choice, params)?;
    let n = be.renderer().count_tokens(&prepared.prompt)?;
    let saturate = |n: usize| u32::try_from(n).unwrap_or(u32::MAX);
    let ignored_fields = prepared.ignored_fields.clone();
    Ok(infr_server::PreparedRequest::new(
        saturate(n),
        be.max_prompt_tokens().map(saturate),
        prepared,
    )
    .ignoring(ignored_fields))
}

/// The OpenAI chat body for a caller that did not prepare the request: [`prepare`] it, then
/// [`run_prepared`].
pub(super) fn run_chat(
    be: &dyn GenBackend,
    messages: &[infr_chat::ChatMessage],
    tools: Option<&serde_json::Value>,
    tool_choice: Option<&infr_chat::ToolChoice>,
    params: &infr_server::GenParams,
    cancel: &Arc<std::sync::atomic::AtomicBool>,
    on_delta: &mut dyn FnMut(infr_chat::Delta),
) -> anyhow::Result<infr_server::ChatOutcome> {
    let prepared = prepare(be, messages, tools, tool_choice, params)?;
    run_prepared(be, prepared, params, cancel, on_delta)
}

/// Generate a [`Prepared`] request, shared by every serve backend: honour a FORCED tool_choice or
/// a `response_format` with the constraint it carries, then stream the reply — through the
/// reasoning/content/tool-call splitter, or for constrained JSON through [`ConstrainedReply`] —
/// with stop sequences applied to the raw text (marker characters left out of it for a format that
/// reads none).
///
/// The request's `logit_bias`, `min_p` and penalties shape a constrained reply too: they reach the
/// constrained decode through the same per-request sampling as a free one, and act within what the
/// grammar allows (a bias cannot force a token the grammar forbids).
///
/// Backend-agnostic by construction — all the per-sequence state (sampling, RNG seed, penalties,
/// stop matcher, abort latch) is created HERE, per call, and handed to the backend explicitly. Two
/// concurrent calls therefore share nothing: that is what makes request A's `temperature` unable to
/// leak into request B (the old thread-local could not offer that guarantee once one thread stepped
/// several sequences).
pub(super) fn run_prepared(
    be: &dyn GenBackend,
    prepared: Prepared,
    params: &infr_server::GenParams,
    cancel: &Arc<std::sync::atomic::AtomicBool>,
    on_delta: &mut dyn FnMut(infr_chat::Delta),
) -> anyhow::Result<infr_server::ChatOutcome> {
    // Refuse before generating, not after: once the weight file has been overwritten under the
    // mapping this process cannot produce a trustworthy reply, and a served answer carries no
    // sign that anything was wrong. One `fstat` per request, on the request thread. See
    // `infr_gguf::watch` for what this can and cannot see.
    be.weights().check()?;
    let Prepared {
        prompt,
        plan,
        call_format,
        declared,
        ignored_fields: _,
    } = prepared;
    // The request's `max_tokens`/`max_completion_tokens` wins; `sampling.max_new` is the
    // server-side default for requests that don't set one (see `GenBackend::max_new_default`).
    let max_new = params
        .max_tokens
        .map_or_else(|| be.max_new_default(), |v| v as usize);
    // THIS sequence's own sampling (temperature/top_p/top_k/seed/penalties) + abort latch + GPU
    // turn. Owned by this call — not installed anywhere ambient — so it cannot be observed by,
    // or leak into, any other in-flight request. The server's `cancel` (client disconnect or
    // deadline) is linked in rather than copied from a piece callback, so it also stops a
    // prefill that has not produced a piece yet.
    let mut req = be
        .request_ctx(request_sampling(params))
        .with_tenant(params.tenant)
        .with_tail_flush(!params.stream)
        .with_cancel(cancel.clone());
    // Only a free reply can reason, and its reasoning's tokens are counted.
    if matches!(plan, Plan::Free { .. }) {
        req = req.with_reply_tokens();
    }
    // A failure that is the request's fault, as the typed error serve answers `400`; `param` is
    // the field whose constraint a backend without grammar support could not apply, `None` for an
    // unconstrained reply.
    let refusal = |e: &anyhow::Error, param: Option<&'static str>| {
        context_length_exceeded(e, "messages", params.max_tokens.is_some())
            .or_else(|| unsupported_sampling(e))
            .or_else(|| unsupported_constraint(e, param?))
    };
    match plan {
        // Forced tool_choice ("required"/named): the grammar-constrained call body (the same
        // llguidance machinery as `Plan::Json` — grammar::constrained_step runs inside the
        // seam decode), parsed from the primed `<tool_call>` opener on. A forced choice is a
        // contract: the reply carries the requested call or no call at all, never ordinary text
        // in its place. A call cut off before it was complete (`max_tokens`, a full context, or
        // a deadline, a hang-up or the server's stop after prefill) is a `200` with
        // `finish_reason: "length"` and no call, as for `Plan::Json`; a grammar that got stuck,
        // or let EOS end the call early, is a server error.
        Plan::ForcedTool(mut constraint) => {
            let mut body = String::new();
            let gstats = be
                .generate(
                    &prompt,
                    max_new,
                    Some(&mut constraint),
                    &req,
                    &mut |p: &str| body.push_str(p),
                )
                .map_err(|e| {
                    refusal(&e, Some("tool_choice")).unwrap_or_else(|| {
                        // Unwrapped: the server tells a client that left by the type.
                        if e.is::<infr_core::RequestCancelled>() {
                            e
                        } else {
                            ForcedCallFailed(e).into()
                        }
                    })
                })?;
            if gstats.grammar_stuck {
                // The call grammar is ours, built from the tools' schemas: one that allows
                // nothing before the call is complete is the server's fault, not the client's.
                return Err(anyhow::anyhow!(
                    "forced tool call grammar allowed no token after {} generated",
                    gstats.n_gen
                ));
            }
            let Some((name, arguments)) = forced_call(call_format, &body, &declared) else {
                // Cut short by the budget, a full context, the server's stop, a deadline or a
                // hang-up: no call came out, and no partial text goes out in its place. Anything
                // else is the grammar letting EOS through mid-call, which is the server's bug.
                use infr_server::Finish;
                let finish = match finish_reason(None, &gstats, max_new, &req) {
                    ended @ (Finish::ContextFull | Finish::Length) => ended,
                    _ if cancel.load(std::sync::atomic::Ordering::Relaxed) => Finish::Length,
                    _ => {
                        return Err(anyhow::anyhow!(
                            "forced tool call did not produce a parseable call"
                        ));
                    }
                };
                return Ok(chat_outcome(finish, &gstats, &req));
            };
            on_delta(infr_chat::Delta::ToolCall { name, arguments });
            Ok(chat_outcome(infr_server::Finish::ToolCalls, &gstats, &req))
        }
        // `response_format`: the constrained reply streams as content as it is decided, or —
        // when the model took the grammar's tool-call branch — fires as calls at the end. A
        // reply cut short (`max_tokens`, a stop sequence) keeps what it produced and says why.
        Plan::Json {
            mut constraint,
            calls,
        } => {
            let mut stops = infr_server::StopMatcher::new(stop_sequences(params));
            let mut reply =
                ConstrainedReply::new(calls, call_format).single_call(params.single_tool_call);
            let stats = be
                .generate(
                    &prompt,
                    max_new,
                    Some(&mut constraint),
                    &req,
                    &mut |piece| {
                        reply.push(
                            &stops.push(&reply_piece(call_format, piece)),
                            &mut *on_delta,
                        );
                        if stops.hit() {
                            req.abort();
                        }
                    },
                )
                .map_err(|e| refusal(&e, Some("response_format")).unwrap_or(e))?;
            if stats.grammar_stuck {
                // The grammar compiled, so the request is not at fault: a schema that accepts
                // nothing is refused when it compiles (a `400`), never as a stuck decode.
                return Err(anyhow::anyhow!(
                    "response_format grammar allowed no token after {} generated",
                    stats.n_gen
                ));
            }
            reply.push(&stops.flush(), &mut *on_delta);
            let finish = if reply.finish(on_delta) {
                infr_server::Finish::ToolCalls
            } else {
                finish_reason(stop_index(params, stops.matched()), &stats, max_new, &req)
            };
            Ok(chat_outcome(finish, &stats, &req))
        }
        Plan::Free { tools, thinking } => {
            let splitter = |tools| {
                infr_chat::ChatStream::new(tools, thinking, call_format)
                    .single_call(params.single_tool_call)
            };
            let watch = params
                .stop_outside_reasoning
                .then(|| splitter(tools.clone()));
            let mut stream = splitter(tools);
            // Stop sequences run on the RAW decoded text, BEFORE the reasoning/tool splitter — so
            // a stop string that spans two tokens still fires, and a partial stop prefix is held
            // back instead of being streamed out (see `StopMatcher`). A hit latches an abort on
            // THIS sequence's own `RequestCtx`, which its decode loop polls after the current
            // token. The matcher and the latch are both per-call locals, so N concurrent requests
            // each stop on their OWN stop strings and nobody else's. A request may ask that the
            // reasoning be left out of the matching ([`ReplyStops`]).
            let mut stops = ReplyStops::new(stop_sequences(params), watch);
            let mut tokens = TokenEnds::default();
            // What the reader was given that no token wrote, and the bytes it was given past that.
            let mut opened = 0;
            let mut sent = 0;
            let stats = {
                let od = &mut *on_delta;
                // Template-prefilled thinking (the PROMPT ends with the `<think>` opener): inject
                // a synthetic opener so the splitter emits the head as Reasoning deltas,
                // mirroring `Chat::turn` — run and serve expose thinking identically.
                if infr_chat::prompt_prefills_think(&prompt) {
                    opened = "<think>".len();
                    stream.push("<think>", &mut *od);
                    stops.opened_by_the_prompt("<think>");
                }
                let mut send =
                    |out: Vec<infr_server::TokenText>, od: &mut dyn FnMut(infr_chat::Delta)| {
                        for run in out {
                            sent += run.text.len();
                            stream.push_with_logprobs(&run.text, run.logprobs, od);
                        }
                    };
                let stats = be
                    .generate(&prompt, max_new, None, &req, &mut |piece: &str| {
                        let piece = reply_piece(call_format, piece);
                        tokens.note(req.take_reply_tokens(), piece.len());
                        send(stops.push(&piece, piece_logprobs(be, &req)), &mut *od);
                        // A stop sequence hit aborts THIS sequence's decode at its next poll,
                        // freeing the GPU slot promptly (the server's `cancel` already reaches it
                        // through `req`).
                        if stops.hit() {
                            req.abort();
                        }
                    })
                    .map_err(|e| refusal(&e, None).unwrap_or(e))?;
                // No stop fired: whatever the matcher was holding back was never a stop prefix.
                send(stops.flush(), &mut *od);
                stats
            };
            stream.finish(on_delta);
            // The tokens after the last piece: they completed no text.
            tokens.note(req.take_reply_tokens(), 0);
            if let Some(matched) = stops.matched() {
                tokens.cut(sent + matched.len());
            }
            let stop = stop_index(params, stops.matched());
            let finish = finish_reason(stop, &stats, max_new, &req);
            let mut outcome = chat_outcome(finish, &stats, &req);
            outcome.reasoning_tokens = stream.reasoning_tokens(opened, &tokens.ends) as u32;
            Ok(outcome)
        }
    }
}

/// A backend's [`infr_llama::grammar::ConstraintUnsupported`] — a model that does not implement
/// constrained generation — as the [`infr_server::ParamError`] serve answers `400`, naming
/// `param`, the field that asked for the constraint.
pub(super) fn unsupported_constraint(
    e: &anyhow::Error,
    param: &'static str,
) -> Option<anyhow::Error> {
    let u = e.downcast_ref::<infr_llama::grammar::ConstraintUnsupported>()?;
    Some(
        infr_server::ParamError {
            param,
            message: format!("{u}: this request needs grammar-constrained generation"),
        }
        .into(),
    )
}

/// Routes a `response_format` reply: content as it arrives, or — when the grammar let the model
/// call tools and it did — calls, parsed once the reply ends. The grammar admits exactly those two
/// shapes, so the first non-blank text decides which one this is.
///
/// Deliberately not `ChatStream`: its reasoning markers and bare-JSON call detection would misread
/// a JSON answer that contains the text `<think>`, or happens to be shaped like a call.
pub(super) struct ConstrainedReply {
    /// `None` until the reply's first non-blank text decides; then whether it is calls. Decided
    /// from the start when the grammar has no call branch.
    calls: Option<bool>,
    /// Text not yet sent: everything so far while undecided, the whole reply for calls.
    held: String,
    /// The declared tools the call block is parsed against (empty when the grammar has no call
    /// branch, and then never consulted).
    tools: infr_chat::ToolSchemas,
    /// How the model writes the calls.
    format: infr_chat::OutputFormat,
    /// Send one call at most.
    single_call: bool,
}

impl ConstrainedReply {
    pub(super) fn new(
        tools: Option<infr_chat::ToolSchemas>,
        format: infr_chat::OutputFormat,
    ) -> Self {
        Self {
            format,
            calls: tools.is_none().then_some(false),
            held: String::new(),
            tools: tools.unwrap_or_default(),
            single_call: false,
        }
    }

    pub(super) fn single_call(mut self, single: bool) -> Self {
        self.single_call = single;
        self
    }

    pub(super) fn push(&mut self, text: &str, on_delta: &mut dyn FnMut(infr_chat::Delta)) {
        if text.is_empty() {
            return;
        }
        if self.calls == Some(false) {
            on_delta(infr_chat::Delta::Content(text.to_string()));
            return;
        }
        self.held.push_str(text);
        if self.calls.is_some() {
            return;
        }
        let head = self.held.trim_start();
        let open = self.format.call_opener();
        if head.starts_with(open) {
            self.calls = Some(true);
        } else if !open.starts_with(head) {
            self.calls = Some(false);
            on_delta(infr_chat::Delta::Content(std::mem::take(&mut self.held)));
        }
    }

    /// Send what is held. Returns whether tool calls were sent. A call block that does not parse
    /// (cut off by `max_tokens`) is sent as content, as an unforced reply's would be.
    pub(super) fn finish(self, on_delta: &mut dyn FnMut(infr_chat::Delta)) -> bool {
        if self.held.is_empty() {
            return false;
        }
        if self.calls == Some(true) {
            let (rest, calls) = if self.single_call {
                self.format.parse_first_call(&self.held, &self.tools)
            } else {
                self.format.parse_calls(&self.held, &self.tools)
            };
            if !calls.is_empty() {
                if !rest.trim().is_empty() {
                    on_delta(infr_chat::Delta::Content(rest));
                }
                for call in calls {
                    on_delta(infr_chat::Delta::ToolCall {
                        name: call.name,
                        arguments: serde_json::to_string(&call.arguments)
                            .expect("serde_json::Value always serializes"),
                    });
                }
                return true;
            }
        }
        let held = infr_chat::strip_markers(&self.held).into_owned();
        on_delta(infr_chat::Delta::Content(held));
        false
    }
}

/// Why an unforced reply ended. `stop` is the request's stop sequence that fired, by its index. A
/// reply that used the whole of its budget is `Length`; one the context ended before that
/// (`ctx_full`) is `ContextFull`, which a client is told is `length` too: reporting it as `stop`
/// says a truncated answer is complete. A reply that ended on EOS is `Stop` even when the EOS was
/// its last allowed token (`natural_stop`; backends that do not report it fall back to the
/// count). One the server's own stop cut short, which `req`'s decode loop saw
/// ([`cut_by_shutdown`](infr_llama::sampling::RequestCtx::cut_by_shutdown)), is `Length` too.
pub(super) fn finish_reason(
    stop: Option<usize>,
    stats: &infr_llama::GenStats,
    max_new: usize,
    req: &infr_llama::sampling::RequestCtx,
) -> infr_server::Finish {
    match stop {
        Some(i) => infr_server::Finish::StopSequence(i),
        None if stats.natural_stop => infr_server::Finish::Stop,
        None if stats.ctx_full => infr_server::Finish::ContextFull,
        None if stats.n_gen >= max_new || req.cut_by_shutdown() => infr_server::Finish::Length,
        None => infr_server::Finish::Stop,
    }
}

/// The wire outcome of one generation. `prompt_tokens` is the WHOLE prompt (OpenAI's
/// `usage.prompt_tokens`), not just the suffix a KV prefix-cache hit left to prefill. `req` says
/// when the first token was generated.
pub(super) fn chat_outcome(
    finish: infr_server::Finish,
    stats: &infr_llama::GenStats,
    req: &infr_llama::sampling::RequestCtx,
) -> infr_server::ChatOutcome {
    infr_server::ChatOutcome {
        finish,
        prompt_tokens: (stats.n_prompt + stats.n_cached) as u32,
        completion_tokens: stats.n_gen as u32,
        cached_tokens: stats.n_cached as u32,
        reasoning_tokens: 0,
        first_token: req.first_token().map(|at| {
            if req.in_blocks() {
                infr_server::FirstToken::InBlock(at)
            } else {
                infr_server::FirstToken::Alone(at)
            }
        }),
    }
}

/// A backend's [`infr_llama::sampling::UnsupportedSampling`] as the server's
/// [`infr_server::ParamError`], which it answers `400` naming the field; `None` for any other
/// error.
pub(super) fn unsupported_sampling(e: &anyhow::Error) -> Option<anyhow::Error> {
    let u = e.downcast_ref::<infr_llama::sampling::UnsupportedSampling>()?;
    Some(
        infr_server::ParamError {
            param: u.param,
            message: u.to_string(),
        }
        .into(),
    )
}

/// The engine's [`infr_llama::ContextOverflow`] as the server's typed
/// [`infr_server::ContextLengthExceeded`], which it answers `400 context_length_exceeded` instead
/// of `500`; `None` for any other error.
///
/// The wording is the server's (`ContextLengthExceeded`'s `Display`), naming `input`, the
/// request field the prompt came from: `messages` for a chat turn, `prompt` for a raw completion.
/// Lowering `max_tokens` is suggested only when the client set it and it is part of the overflow.
/// The length quoted is the usable one: the engine keeps a row of the context in reserve, so a
/// request the size of the whole context is refused too, and quoting the full size would read as
/// "fits".
pub(super) fn context_length_exceeded(
    e: &anyhow::Error,
    input: &str,
    client_set_max_tokens: bool,
) -> Option<anyhow::Error> {
    let o = e.downcast_ref::<infr_llama::ContextOverflow>()?;
    let usable = o.max_ctx.saturating_sub(1);
    Some(
        if o.r#gen == 0 {
            infr_server::ContextLengthExceeded::prompt_too_long(input, usable, o.prompt)
        } else {
            infr_server::ContextLengthExceeded::reply_too_long(
                input,
                usable,
                o.prompt,
                o.r#gen,
                client_set_max_tokens,
            )
        }
        .into(),
    )
}
