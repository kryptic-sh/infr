//! The `/v1/chat/completions` handler and its non-streaming and streaming paths.

use super::*;
use crate::turn::{Part, Turn, run_turn};

const ENDPOINT: Endpoint = Endpoint {
    route: "/v1/chat/completions",
    input: CHAT_INPUT,
    new_id: make_id,
};

const COUNT_ENDPOINT: Endpoint = Endpoint {
    route: "/v1/chat/completions/input_tokens",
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
        ..
    } = admitted;

    if ctx.stream {
        streaming(entry, ready, messages, tools, tool_choice, params, ctx).await
    } else {
        non_streaming(entry, ready, messages, tools, tool_choice, params, ctx).await
    }
}

/// `POST /v1/chat/completions/input_tokens`: count input tokens for a Chat Completions request
/// without generating. Bearer auth is [`require_auth`], layered in front of it by
/// [`build_router`].
pub async fn chat_input_tokens_handler(
    State(state): State<AppState>,
    headers: HeaderMap,
    body: Result<Json<ChatRequest>, JsonRejection>,
) -> Response {
    let Json(req) = match body {
        Ok(j) => j,
        Err(e) => return openai_response(&refuse_body(&state, COUNT_ENDPOINT.route, e)),
    };
    match admit::count_tokens(&state, &headers, COUNT_ENDPOINT, &req.model, parse(&req)).await {
        Ok(counted) => Json(serde_json::json!({
            "object": "response.input_tokens",
            "input_tokens": counted.input_tokens,
        }))
        .into_response(),
        Err(failure) => openai_response(&failure),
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
pub struct ChatPrompt {
    pub messages: Vec<ChatMessage>,
    pub tools: Option<serde_json::Value>,
    pub tool_choice: Option<ToolChoice>,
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
            ignored_fields: p.ignored_fields.clone(),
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
    let want_logprobs = params.logprobs;
    let prompt = ChatPrompt {
        messages,
        tools,
        tool_choice,
    };
    let turn = match run_turn(&entry, prepared, prompt, params, &ctx, CHAT_INPUT).await {
        Ok(turn) => turn,
        Err(failure) => return openai_response(&failure),
    };
    let mut reasoning = String::new();
    let mut content = String::new();
    let mut tool_calls: Vec<OAIToolCall> = Vec::new();
    for part in turn.parts {
        match part {
            Part::Reasoning(t) => reasoning.push_str(&t),
            Part::Text(t) => content.push_str(&t),
            Part::ToolCall { name, arguments } => {
                let index = tool_calls.len();
                tool_calls.push(oai_tool_call(&ctx.cid, index, name, arguments));
            }
            Part::CustomToolCall { name, input } => {
                let index = tool_calls.len();
                tool_calls.push(oai_tool_call(
                    &ctx.cid,
                    index,
                    name,
                    serde_json::json!({ "input": input }).to_string(),
                ));
            }
        }
    }
    let Turn {
        logprobs,
        outcome,
        finish,
        ..
    } = turn;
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
                    Some(content)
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
    run_streamed(&entry, &ctx, Wire::OPENAI, move |mut job| {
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
                        let tc = oai_tool_call(cid, tc_index, name, arguments);
                        tc_index += 1;
                        saw_tool_call = true;
                        DeltaPayload {
                            tool_calls: Some(vec![tc]),
                            ..Default::default()
                        }
                    }
                    Delta::CustomToolCall { name, input } => {
                        let tc = oai_tool_call(
                            cid,
                            tc_index,
                            name,
                            serde_json::json!({ "input": input }).to_string(),
                        );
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

fn oai_tool_call(cid: &str, index: usize, name: String, arguments: String) -> OAIToolCall {
    OAIToolCall {
        index,
        id: tool_call_id(cid, index),
        kind: "function",
        function: OAIFunction { name, arguments },
    }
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
