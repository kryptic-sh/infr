//! One served reply: constraints, streaming and its finish reason.

use super::constrained::ConstrainedReply;
use super::prepare::{Plan, Prepared, prepare, refuse_embedding_only};
use super::stops::ReplyStops;
use super::*;

/// Map the validated request params onto the seam's per-request sampling scope. An ABSENT request
/// field stays `None`, so the decode loop keeps inheriting the `SamplingCfg` defaults for it —
/// only an EXPLICIT field overrides.
pub(super) fn request_sampling(
    p: &infr_server::GenParams,
) -> infr_llama::sampling::RequestSampling {
    infr_llama::sampling::RequestSampling {
        temp: p.temperature,
        top_k: p.top_k,
        top_p: p.top_p,
        seed: p.seed,
        presence_penalty: p.presence_penalty,
        frequency_penalty: p.frequency_penalty,
        repeat_penalty: p.repeat_penalty,
        repeat_last_n: p.repeat_last_n,
        min_p: p.min_p,
        logit_bias: p.logit_bias.clone(),
        logprobs: p.logprobs.then_some(p.top_logprobs),
    }
}

/// [`GenBackend::generate_ids`] (when `tokens` is `Some`) or [`GenBackend::generate`], where a
/// reply the server's stop cut before its first token is [`infr_core::Error::Aborted`], which the
/// server answers `503`.
fn generate_reply(
    be: &dyn GenBackend,
    prompt: &str,
    tokens: Option<&[u32]>,
    max_new: usize,
    constraint: Option<&mut infr_llama::grammar::Constraint>,
    req: &infr_llama::sampling::RequestCtx,
    on_piece: &mut dyn FnMut(&str),
) -> anyhow::Result<infr_llama::GenStats> {
    let stats = match tokens {
        Some(ids) => be.generate_ids(ids, max_new, constraint, req, on_piece)?,
        None => be.generate(prompt, max_new, constraint, req, on_piece)?,
    };
    check_aborted(stats, max_new, req)
}

fn check_aborted(
    stats: infr_llama::GenStats,
    max_new: usize,
    req: &infr_llama::sampling::RequestCtx,
) -> anyhow::Result<infr_llama::GenStats> {
    if stats.n_gen == 0 && max_new > 0 && !stats.natural_stop && req.cut_by_shutdown() {
        return Err(infr_core::Error::Aborted.into());
    }
    Ok(stats)
}

/// The `/v1/completions` body shared by every serve backend: the raw prompt (plus BOS when the model
/// wants one) is continued as plain text, with stop sequences applied to the decoded stream.
pub(super) fn run_completion(
    be: &dyn GenBackend,
    prompt: &str,
    params: &infr_server::GenParams,
    cancel: &Arc<std::sync::atomic::AtomicBool>,
    on_text: &mut dyn FnMut(&str),
    on_logprob: Option<&mut dyn FnMut(infr_chat::TokenLogprob)>,
) -> anyhow::Result<infr_server::ChatOutcome> {
    refuse_embedding_only(be)?;
    let prompt = be.renderer().with_bos(prompt);
    // No text and no BOS is no tokens: the request's fault, not the engine failure it would be.
    if prompt.is_empty() {
        return Err(infr_server::ParamError::empty_prompt().into());
    }
    run_completion_with(
        be,
        params,
        cancel,
        on_text,
        on_logprob,
        |max_new, req, on_piece| generate_reply(be, &prompt, None, max_new, None, req, on_piece),
    )
}

/// Token-id twin of [`run_completion`], driven by [`ChatGenerator::complete_prepared`](infr_server::ChatGenerator::complete_prepared)
/// with the tokens prepared in admission so the prompt is tokenized once.
pub(super) fn run_completion_tokens(
    be: &dyn GenBackend,
    prompt_tokens: &[u32],
    params: &infr_server::GenParams,
    cancel: &Arc<std::sync::atomic::AtomicBool>,
    on_text: &mut dyn FnMut(&str),
    on_logprob: Option<&mut dyn FnMut(infr_chat::TokenLogprob)>,
) -> anyhow::Result<infr_server::ChatOutcome> {
    if prompt_tokens.is_empty() {
        return Err(infr_server::ParamError::empty_prompt().into());
    }
    run_completion_with(
        be,
        params,
        cancel,
        on_text,
        on_logprob,
        |max_new, req, on_piece| {
            let stats = be.generate_ids(prompt_tokens, max_new, None, req, on_piece)?;
            check_aborted(stats, max_new, req)
        },
    )
}

fn run_completion_with(
    be: &dyn GenBackend,
    params: &infr_server::GenParams,
    cancel: &Arc<std::sync::atomic::AtomicBool>,
    on_text: &mut dyn FnMut(&str),
    mut on_logprob: Option<&mut dyn FnMut(infr_chat::TokenLogprob)>,
    run: impl FnOnce(
        usize,
        &infr_llama::sampling::RequestCtx,
        &mut dyn FnMut(&str),
    ) -> anyhow::Result<infr_llama::GenStats>,
) -> anyhow::Result<infr_server::ChatOutcome> {
    be.weights().check()?;
    let max_new = params
        .max_tokens
        .map_or_else(|| be.max_new_default(), |v| v as usize);
    let req = be
        .request_ctx(request_sampling(params))
        .with_tenant(params.tenant)
        .with_session(params.session)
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
    let stats = run(max_new, &req, &mut |piece: &str| {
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
pub(super) fn reply_piece(
    format: infr_chat::OutputFormat,
    piece: &str,
) -> std::borrow::Cow<'_, str> {
    match format {
        infr_chat::OutputFormat::Mistral { .. }
        | infr_chat::OutputFormat::Harmony
        | infr_chat::OutputFormat::Cohere2Moe => piece.into(),
        infr_chat::OutputFormat::Tagged => infr_chat::strip_markers(piece),
    }
}

/// The `(name, arguments JSON)` of every call the reply forced under `format` holds, `body` being
/// what followed [`infr_chat::OutputFormat::call_primer`]; empty when it holds no complete call.
/// An action block of Cohere2MoE writes one call or, with `parallel_tool_calls`, several.
pub(super) fn forced_calls(
    format: infr_chat::OutputFormat,
    body: &str,
    declared: &infr_chat::ToolSchemas,
) -> Vec<(String, String)> {
    match format {
        infr_chat::OutputFormat::Tagged => forced_tool_call(body).into_iter().collect(),
        infr_chat::OutputFormat::Mistral { .. }
        | infr_chat::OutputFormat::Harmony
        | infr_chat::OutputFormat::Cohere2Moe => {
            let reply = format!("{}{body}", format.call_opener());
            let (_, calls) = format.parse_calls(&reply, declared);
            calls
                .into_iter()
                .filter_map(|call| Some((call.name, serde_json::to_string(&call.arguments).ok()?)))
                .collect()
        }
    }
}

/// Extract the raw string `input` from a `ToolCall`'s JSON arguments when a free/text-mode
/// custom tool call came through a dialect parser (`{"input": "..."}` or `{"value": "..."}`).
fn extract_custom_input_value(arguments: &serde_json::Value) -> String {
    if let serde_json::Value::Object(map) = arguments
        && map.len() == 1
        && let Some(serde_json::Value::String(s)) = map.get("input").or_else(|| map.get("value"))
    {
        return s.clone();
    }
    serde_json::to_string(arguments).expect("serde_json::Value always serializes")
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

/// The OpenAI chat body for a caller that did not prepare the request: [`prepare()`] it, then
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
        tokens: prompt_tokens,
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
        .with_session(params.session)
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
        // mskr grammar machinery as `Plan::Json` — grammar::constrained_step runs inside the
        // seam decode), parsed from the primed `<tool_call>` opener on. A forced choice is a
        // contract: the reply carries the requested call or no call at all, never ordinary text
        // in its place. A call cut off before it was complete (`max_tokens`, a full context, or
        // a deadline, a hang-up or the server's stop after prefill) is a `200` with
        // `finish_reason: "length"` and no call, as for `Plan::Json`; a grammar that got stuck,
        // or let EOS end the call early, is a server error.
        Plan::ForcedTool(mut constraint) => {
            let mut body = String::new();
            let gstats = generate_reply(
                be,
                &prompt,
                prompt_tokens.as_deref(),
                max_new,
                Some(&mut constraint),
                &req,
                &mut |p: &str| body.push_str(p),
            )
            .map_err(|e| {
                refusal(&e, Some("tool_choice")).unwrap_or_else(|| {
                    // Unwrapped: the server tells a client that left, and its own stop, by
                    // the type.
                    if e.is::<infr_core::RequestCancelled>()
                        || infr_core::shutdown::is_shutdown_abort(&*e)
                    {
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
            let calls = forced_calls(call_format, &body, &declared);
            if calls.is_empty() {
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
            }
            for (name, arguments) in calls {
                on_delta(infr_chat::Delta::ToolCall { name, arguments });
            }
            Ok(chat_outcome(infr_server::Finish::ToolCalls, &gstats, &req))
        }
        // Forced Responses API `custom` tool: raw `input` string generated directly (grammar-
        // constrained when `format.type == "grammar"`, unconstrained when `format.type == "text"`).
        Plan::ForcedCustom {
            name,
            mut constraint,
        } => {
            let mut body = String::new();
            let gstats = generate_reply(
                be,
                &prompt,
                prompt_tokens.as_deref(),
                max_new,
                constraint.as_mut(),
                &req,
                &mut |p: &str| body.push_str(&reply_piece(call_format, p)),
            )
            .map_err(|e| {
                refusal(&e, constraint.as_ref().map(|_| "tool_choice")).unwrap_or_else(|| {
                    if e.is::<infr_core::RequestCancelled>()
                        || infr_core::shutdown::is_shutdown_abort(&*e)
                    {
                        e
                    } else {
                        ForcedCallFailed(e).into()
                    }
                })
            })?;
            if gstats.grammar_stuck {
                return Err(anyhow::anyhow!(
                    "forced custom tool grammar allowed no token after {} generated",
                    gstats.n_gen
                ));
            }
            let finish = finish_reason(None, &gstats, max_new, &req);
            if !gstats.natural_stop
                && (matches!(
                    finish,
                    infr_server::Finish::ContextFull | infr_server::Finish::Length
                ) || cancel.load(std::sync::atomic::Ordering::Relaxed))
            {
                return Ok(chat_outcome(finish, &gstats, &req));
            }
            let input = if constraint.is_some() {
                body
            } else {
                let (_, calls) = call_format.parse_calls(&body, &declared);
                calls
                    .into_iter()
                    .find(|c| c.name == name)
                    .map_or(body, |call| extract_custom_input_value(&call.arguments))
            };
            // The reader needs the markers; the input is the tool's own text, and no marker
            // character is part of anything sent.
            let input = infr_chat::strip_markers(&input).into_owned();
            on_delta(infr_chat::Delta::CustomToolCall { name, input });
            Ok(chat_outcome(infr_server::Finish::ToolCalls, &gstats, &req))
        }
        // `response_format`: the constrained reply streams as content as it is decided, or —
        // when the model took the grammar's tool-call branch — fires as calls at the end. A
        // reply cut short (`max_tokens`, a stop sequence) keeps what it produced and says why.
        Plan::Json {
            mut constraint,
            calls,
        } => {
            // A harmony reply's headers are never matched: its reader tells them apart, from
            // the header the prompt ends in on.
            let harmony = call_format == infr_chat::OutputFormat::Harmony;
            let watch = harmony.then(|| {
                infr_chat::ChatStream::new(None, false, call_format).header_names(&declared)
            });
            let mut stops = ReplyStops::new(stop_sequences(params), watch);
            stops.read_reasoning();
            if let Some(prefill) = call_format.reply_prefill(&prompt) {
                stops.opened_by_the_prompt(&prefill);
            }
            let mut reply =
                ConstrainedReply::new(calls, call_format).single_call(params.single_tool_call);
            let stats = generate_reply(
                be,
                &prompt,
                prompt_tokens.as_deref(),
                max_new,
                Some(&mut constraint),
                &req,
                &mut |piece| {
                    for run in stops.push(&reply_piece(call_format, piece), Vec::new()) {
                        reply.push(&run.text, &mut *on_delta);
                    }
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
            for run in stops.flush() {
                reply.push(&run.text, &mut *on_delta);
            }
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
                    .header_names(&declared)
            };
            // A harmony reply's headers are never matched, so it needs the splitter too.
            let harmony = call_format == infr_chat::OutputFormat::Harmony;
            let watch = (params.stop_outside_reasoning || harmony).then(|| splitter(tools.clone()));
            let mut stream = splitter(tools);
            // Stop sequences run on the RAW decoded text, BEFORE the reasoning/tool splitter — so
            // a stop string that spans two tokens still fires, and a partial stop prefix is held
            // back instead of being streamed out (see `StopMatcher`). A hit latches an abort on
            // THIS sequence's own `RequestCtx`, which its decode loop polls after the current
            // token. The matcher and the latch are both per-call locals, so N concurrent requests
            // each stop on their OWN stop strings and nobody else's. A request may ask that the
            // reasoning be left out of the matching ([`ReplyStops`]).
            let mut stops = ReplyStops::new(stop_sequences(params), watch);
            if !params.stop_outside_reasoning {
                stops.read_reasoning();
            }
            let mut tokens = TokenEnds::default();
            // What the reader was given that no token wrote, and the bytes it was given past that.
            let mut opened = 0;
            let mut sent = 0;
            let stats = {
                let od = &mut *on_delta;
                // What the PROMPT already opened of the reply (a `<think>`): inject it so the
                // splitter emits the head as Reasoning deltas, mirroring `Chat::turn` — run and
                // serve expose thinking identically.
                if let Some(prefill) = call_format.reply_prefill(&prompt) {
                    opened = prefill.len();
                    stream.push(&prefill, &mut *od);
                    stops.opened_by_the_prompt(&prefill);
                }
                // Returns whether the reply has written the one call it may make.
                let mut send =
                    |out: Vec<infr_server::TokenText>, od: &mut dyn FnMut(infr_chat::Delta)| {
                        for run in out {
                            sent += run.text.len();
                            stream.push_with_logprobs(&run.text, run.logprobs, od);
                        }
                        stream.call_complete()
                    };
                let stats = generate_reply(
                    be,
                    &prompt,
                    prompt_tokens.as_deref(),
                    max_new,
                    None,
                    &req,
                    &mut |piece: &str| {
                        let piece = reply_piece(call_format, piece);
                        tokens.note(req.take_reply_tokens(), piece.len());
                        let called = send(stops.push(&piece, piece_logprobs(be, &req)), &mut *od);
                        // A stop sequence hit, or the end of the only call the reply may make,
                        // aborts THIS sequence's decode at its next poll, freeing the GPU slot
                        // promptly (the server's `cancel` already reaches it through `req`).
                        if called || stops.hit() {
                            req.abort();
                        }
                    },
                )
                .map_err(|e| refusal(&e, None).unwrap_or(e))?;
                // No stop fired: whatever the matcher was holding back was never a stop prefix.
                send(stops.flush(), &mut *od);
                stats
            };
            // Not the finish reason: a deadline or a hang-up that cut the reply reads as `Stop`.
            if !stats.natural_stop {
                stream.cut_short();
            }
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
