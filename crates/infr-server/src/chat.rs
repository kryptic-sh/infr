//! The `/v1/chat/completions` handler and its non-streaming and streaming paths.

use super::*;

/// Bearer auth for this route is [`require_auth`], layered in front of it by [`build_router`].
pub async fn chat_completions_handler(
    State(state): State<AppState>,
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
    params.max_tokens = clamp_max_tokens(params.max_tokens, max_reply_tokens(&state.cfg));
    params.tenant = request_tenant(&state.cfg, &headers);
    let (messages, tools, tool_choice) = match engine_input(&req) {
        Ok(input) => input,
        Err(e) => return param_error(Some(e.param), e.message),
    };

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
        tracing::warn!(
            req = ctx.id,
            error = %format_args!("{e:#}"),
            "request refused before generation"
        );
        return error_response(&e, CHAT_INPUT);
    }

    if ctx.stream {
        streaming(entry, prepared, messages, tools, tool_choice, params, ctx).await
    } else {
        non_streaming(entry, prepared, messages, tools, tool_choice, params, ctx).await
    }
}

/// What a chat request hands the generator besides its parameters: the messages, the `tools`
/// array and the normalised `tool_choice`.
type EngineInput = (Vec<ChatMessage>, Option<serde_json::Value>, Option<String>);

/// The request's [`EngineInput`], or the field at fault.
fn engine_input(req: &ChatRequest) -> Result<EngineInput, ParamError> {
    if req.messages.is_empty() {
        return Err(ParamError {
            param: CHAT_INPUT,
            message: "messages must contain at least one message".into(),
        });
    }
    let messages = req
        .messages
        .iter()
        .map(dto_to_engine)
        .collect::<Result<Vec<_>, _>>()?;
    // Pass the request's `tools` array THROUGH as a Value (moved into the blocking task) — no
    // Value→string→Value round-trip.
    let tools: Option<serde_json::Value> = req.tools.clone();
    // A PRESENT-but-malformed forced tool_choice is a 400, not a silent downgrade to "auto".
    let tool_choice: Option<String> = match req.tool_choice.as_ref() {
        None | Some(serde_json::Value::Null) => None,
        Some(v) => tool_choice_str(v)?,
    };
    // …and a WELL-FORMED forced choice the server cannot honour is a 400 too: the constraint
    // builder ignores `tool_choice` entirely when `tools` is absent, so without this the request
    // would quietly generate ordinary text instead.
    validate_tools(tools.as_ref())?;
    validate_tool_choice(tool_choice.as_deref(), tools.as_ref())?;
    Ok((messages, tools, tool_choice))
}

// ---------------------------------------------------------------------------
// Non-streaming path
// ---------------------------------------------------------------------------

pub async fn non_streaming(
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
        let mut logprobs: Vec<infr_chat::TokenLogprob> = Vec::new();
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

pub async fn streaming(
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
        // First chunk: the role delta, before any text.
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
        let mut pending_logprobs: Vec<infr_chat::TokenLogprob> = Vec::new();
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
        // nothing above settled the stream it first reports the request as failed.
    })
    .await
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
        .expect("strings and numbers always serialize, a non-finite float as null")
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
        .expect("strings and numbers always serialize, a non-finite float as null")
}

#[cfg(test)]
#[path = "chat_tests.rs"]
mod tests;
