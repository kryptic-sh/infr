//! The `/v1/chat/completions` handler and its non-streaming and streaming paths.

use super::*;

const ENDPOINT: Endpoint = Endpoint {
    route: "/v1/chat/completions",
    input: CHAT_INPUT,
    new_id: make_id,
};

/// Bearer auth for this route is [`require_auth`], layered in front of it by [`build_router`].
pub async fn chat_completions_handler(
    State(state): State<AppState>,
    headers: HeaderMap,
    body: Result<Json<ChatRequest>, JsonRejection>,
) -> Response {
    let Json(req) = match body {
        Ok(j) => j,
        Err(e) => return openai_response(&refuse_body(&state, ENDPOINT.route, e)),
    };
    let asked = Asked {
        model: &req.model,
        stream: req.stream,
        stream_options: req.stream_options.as_ref(),
    };
    let admitted = match admit(&state, &headers, ENDPOINT, asked, parse(&req)).await {
        Ok(admitted) => admitted,
        Err(failure) => return openai_response(&failure),
    };
    let Admitted {
        entry,
        ctx,
        params,
        prompt:
            ChatPrompt {
                messages,
                tools,
                tool_choice,
            },
        ready,
    } = admitted;

    if ctx.stream {
        streaming(entry, ready, messages, tools, tool_choice, params, ctx).await
    } else {
        non_streaming(entry, ready, messages, tools, tool_choice, params, ctx).await
    }
}

/// The parameters and prompt of `req`, or the first fault in its fields.
fn parse(req: &ChatRequest) -> Result<(GenParams, ChatPrompt), Failure> {
    unsupported::check(req).map_err(|e| Failure::invalid_param(&e.param, e.message))?;
    let params = GenParams::from_request(req)?;
    Ok((params, engine_input(req)?))
}

/// What a chat request hands the generator besides its parameters: the messages, the `tools`
/// array and the parsed `tool_choice`.
struct ChatPrompt {
    messages: Vec<ChatMessage>,
    tools: Option<serde_json::Value>,
    tool_choice: Option<ToolChoice>,
}

impl Prompt for ChatPrompt {
    type Ready = PreparedRequest;

    fn size(&self) -> (usize, usize) {
        let chars = self.messages.iter().map(|m| m.content.len()).sum();
        (self.messages.len(), chars)
    }

    fn prepare(
        &self,
        engine: &dyn ChatGenerator,
        params: &GenParams,
    ) -> anyhow::Result<Option<Counted<PreparedRequest>>> {
        let prepared = engine.prepare(
            &self.messages,
            self.tools.as_ref(),
            self.tool_choice.as_ref(),
            params,
        )?;
        Ok(prepared.map(|p| Counted {
            tokens: p.prompt_tokens,
            max: p.context_length,
            ready: p,
        }))
    }
}

/// The request's [`ChatPrompt`], or the field at fault.
fn engine_input(req: &ChatRequest) -> Result<ChatPrompt, ParamError> {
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
    let tool_choice: Option<ToolChoice> = match req.tool_choice.as_ref() {
        None | Some(serde_json::Value::Null) => None,
        Some(v) => Some(parse_tool_choice(v)?),
    };
    // …and a WELL-FORMED forced choice the server cannot honour is a 400 too: the constraint
    // builder ignores `tool_choice` entirely when `tools` is absent, so without this the request
    // would quietly generate ordinary text instead.
    validate_tools(tools.as_ref())?;
    validate_tool_choice(tool_choice.as_ref(), tools.as_ref())?;
    Ok(ChatPrompt {
        messages,
        tools,
        tool_choice,
    })
}

// ---------------------------------------------------------------------------
// Non-streaming path
// ---------------------------------------------------------------------------

pub async fn non_streaming(
    entry: ModelEntry,
    prepared: Option<PreparedRequest>,
    messages: Vec<ChatMessage>,
    tools: Option<serde_json::Value>,
    tool_choice: Option<ToolChoice>,
    params: GenParams,
    ctx: ReqCtx,
) -> Response {
    let cid_blk = ctx.cid.clone();
    let stats_blk = ctx.count.stats.clone();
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
            tool_choice.as_ref(),
            &params,
            cancel,
            &mut |delta| {
                tally.mark_first_delta();
                match delta {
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
                }
            },
        )?;

        Ok((reasoning, content, tool_calls, logprobs, outcome, tally))
    })
    .await;
    let ((reasoning, content, tool_calls, logprobs, outcome, tally), deadline_hit) = match ran {
        Ok(ran) => ran,
        Err(failure) => return openai_response(&failure),
    };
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
    } else if deadline_hit && outcome.finish != Finish::ContextFull {
        Finish::Length
    } else {
        outcome.finish
    };
    // Fold the request's tallies in ONCE, here, and log its completion line.
    ctx.settle(&tally, outcome, finish);
    let ReqCtx {
        cid,
        model_id,
        created,
        ..
    } = ctx;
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
            context_full: finish == Finish::ContextFull,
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
    tool_choice: Option<ToolChoice>,
    params: GenParams,
    ctx: ReqCtx,
) -> Response {
    // The job's own copy: it runs on the blocking thread, past this borrow of `ctx`.
    let own = ctx.clone();
    run_streamed(&entry, &ctx, move |mut job| {
        let ReqCtx {
            cid,
            model_id,
            created,
            include_usage,
            count,
            ..
        } = &own;
        let (created, include_usage) = (*created, *include_usage);
        // First chunk: the role delta, before any text.
        job.send(sse_chunk(
            cid,
            model_id,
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
            tool_choice.as_ref(),
            &params,
            &job.cancel,
            &mut |delta| {
                tally.mark_first_delta();
                let payload = match delta {
                    Delta::Logprob(t) => {
                        pending_logprobs.push(t);
                        return;
                    }
                    Delta::Reasoning(t) => {
                        tally.on_text_delta(&count.stats);
                        DeltaPayload {
                            reasoning_content: Some(t),
                            ..Default::default()
                        }
                    }
                    Delta::Content(t) => {
                        tally.on_text_delta(&count.stats);
                        DeltaPayload {
                            content: Some(t),
                            ..Default::default()
                        }
                    }
                    Delta::ToolCall { name, arguments } => {
                        let tc = OAIToolCall {
                            index: tc_index,
                            id: tool_call_id(cid, tc_index),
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
                job.send(sse_chunk(cid, model_id, created, payload, logprobs, None));
            },
        );

        match res {
            Ok(outcome) => {
                // Same honesty rule as the non-streaming path: a deadline is "length", and a
                // tool call still wins. The finish is claimed either way, so that a timer that
                // fires from here on finds the reply done.
                let claimed = job.finish(outcome.finish);
                let finish = if saw_tool_call {
                    Finish::ToolCalls
                } else {
                    claimed
                };
                job.settle(&own, &tally, outcome, finish);
                // Finish chunk: empty delta + finish_reason. Entries a generator emitted with no
                // text after them ride here rather than being lost.
                let last_logprobs = if pending_logprobs.is_empty() {
                    None
                } else {
                    Some(ChatLogprobs::from_tokens(&pending_logprobs))
                };
                job.send(sse_chunk(
                    cid,
                    model_id,
                    created,
                    DeltaPayload::default(),
                    last_logprobs,
                    Some(finish),
                ));
                if include_usage {
                    job.send(sse_usage_chunk(cid, model_id, created, &outcome));
                }
                // The finish chunk above IS this stream's terminal frame, so the guard must not
                // also report a failure when it drops.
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
    finish: Option<Finish>,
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
            finish_reason: finish.map(|f| f.as_str().into()),
            context_full: finish == Some(Finish::ContextFull),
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
