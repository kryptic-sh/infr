//! `POST /v1/completions` — the legacy OpenAI text-completion endpoint: a raw prompt continued as
//! text, with no chat template. This is what FIM (`<|fim_prefix|>…`) clients and plain
//! autocompletion use.

use super::*;

/// Why a token-id prompt is refused. OpenAI's legacy route accepts `[1, 2, 3]`, this one takes
/// text only, because the raw path hands the backend a string.
const TOKEN_ARRAY: &str = "token-array prompts are not supported; send the prompt as text";

/// The request field a raw completion's prompt comes from, which its prompt errors name.
const INPUT: &str = "prompt";

/// A `/v1/completions` request (OpenAI's legacy wire format). Unknown fields are ignored, as on the
/// chat route — `user` among them, which OpenAI clients send routinely.
#[derive(Debug, Deserialize)]
pub struct CompletionRequest {
    #[serde(default)]
    model: String,
    #[serde(default)]
    prompt: serde_json::Value,
    #[serde(default)]
    suffix: Option<serde_json::Value>,
    #[serde(default)]
    stream: bool,
    #[serde(default)]
    echo: bool,
    /// Read through the chat route's `whole_number`, so `1.0` is `1` and a bad value names `n`.
    #[serde(default)]
    n: Option<serde_json::Value>,
    /// `-1` means "not set", as on the chat route: the server's default reply budget.
    #[serde(default, deserialize_with = "minus_one_is_unset")]
    max_tokens: Option<u32>,
    #[serde(default)]
    temperature: Option<f32>,
    #[serde(default)]
    top_p: Option<f32>,
    #[serde(default, deserialize_with = "whole_or_absent")]
    top_k: Option<i64>,
    /// `-1` means "not set" (a random seed), as on the chat route.
    #[serde(default, deserialize_with = "minus_one_is_unset")]
    seed: Option<u64>,
    #[serde(default)]
    stop: Option<serde_json::Value>,
    #[serde(default)]
    presence_penalty: Option<f32>,
    #[serde(default)]
    frequency_penalty: Option<f32>,
    #[serde(default)]
    repeat_penalty: Option<f32>,
    #[serde(default)]
    repeat_last_n: Option<serde_json::Value>,
    /// llama.cpp/vLLM extension, as on the chat route (0 = off).
    #[serde(default)]
    min_p: Option<f32>,
    /// OpenAI `logit_bias`: `{"<token id>": bias}`. Kept as sent, for the same reason as on the
    /// chat route: a malformed map is a `400` naming the parameter, not a body-parse failure.
    #[serde(default)]
    logit_bias: Option<LogitBiasArg>,
    /// OpenAI `stream_options`; only `include_usage` is read.
    #[serde(default)]
    stream_options: Option<StreamOptions>,
    /// OpenAI `best_of`: sample several server-side and return the best. Only the one choice `n`
    /// names is served, so this is refused unless it asks for the same.
    #[serde(default)]
    best_of: Option<serde_json::Value>,
    /// OpenAI `logprobs` on the legacy route is a COUNT, where the chat route's is a flag. Both
    /// spellings are accepted: `true` with no `top_logprobs` means `MAX_TOP_LOGPROBS`, and a number
    /// `n` means `top_logprobs: n` (evaluation harnesses send the number). `0` still asks for the
    /// chosen tokens' log probabilities, with no alternatives.
    #[serde(default)]
    logprobs: Option<LogprobsArg>,
    /// OpenAI `top_logprobs`: how many most likely alternatives to include per token.
    #[serde(default)]
    top_logprobs: Option<serde_json::Value>,
}

/// The count is kept as sent and read through `whole_number`, as `n` and `top_logprobs` are.
#[derive(Debug, Clone, Deserialize)]
#[serde(untagged)]
enum LogprobsArg {
    Flag(bool),
    Count(serde_json::Value),
}

impl CompletionRequest {
    /// The sampling fields in the shape [`GenParams::from_request`] validates.
    fn sampling_shape(&self) -> ChatRequest {
        // The legacy count spelling folds into the chat shape's flag plus a `top_logprobs` number.
        // An explicit `top_logprobs` wins. Any count turns the flag on: `0` is "the chosen token
        // only", not "off" (that is an absent or null `logprobs`).
        let (logprobs, top_logprobs) = match &self.logprobs {
            Some(LogprobsArg::Flag(b)) => (Some(*b), self.top_logprobs.clone()),
            Some(LogprobsArg::Count(n)) => (
                Some(true),
                self.top_logprobs.clone().or_else(|| Some(n.clone())),
            ),
            None => (None, self.top_logprobs.clone()),
        };
        ChatRequest {
            model: self.model.clone(),
            messages: Vec::new(),
            stream: self.stream,
            tools: None,
            tool_choice: None,
            max_tokens: self.max_tokens,
            max_completion_tokens: None,
            temperature: self.temperature,
            top_p: self.top_p,
            top_k: self.top_k,
            seed: self.seed,
            stop: self.stop.clone(),
            presence_penalty: self.presence_penalty,
            frequency_penalty: self.frequency_penalty,
            repeat_penalty: self.repeat_penalty,
            repeat_last_n: self.repeat_last_n.clone(),
            min_p: self.min_p,
            logit_bias: self.logit_bias.clone(),
            n: self.n.clone(),
            logprobs,
            top_logprobs,
            stream_options: None,
            response_format: None,
        }
    }

    /// The single prompt string: a string, or a one-element array of one.
    fn prompt_text(&self) -> Result<String, ParamError> {
        let bad = |message: &str| ParamError {
            param: "prompt",
            message: message.into(),
        };
        match &self.prompt {
            serde_json::Value::String(s) => Ok(s.clone()),
            serde_json::Value::Array(a) if a.is_empty() => Err(bad("prompt is required")),
            serde_json::Value::Array(a) if a.len() == 1 && a[0].is_string() => a[0]
                .as_str()
                .map(str::to_owned)
                .ok_or_else(|| bad(TOKEN_ARRAY)),
            // Several strings: the batched shape OpenAI also accepts.
            serde_json::Value::Array(a) if a.iter().all(serde_json::Value::is_string) => {
                Err(bad("batched prompts are not supported; send one"))
            }
            serde_json::Value::Array(_) => Err(bad(TOKEN_ARRAY)),
            serde_json::Value::Null => Err(bad("prompt is required")),
            _ => Err(bad("prompt must be a string")),
        }
    }

    fn validate(&self) -> Result<(), ParamError> {
        if self.suffix.as_ref().is_some_and(|s| !s.is_null()) {
            return Err(ParamError {
                param: "suffix",
                message: "suffix is not supported; put the model's FIM tokens in the prompt".into(),
            });
        }
        if whole_number("best_of", self.best_of.as_ref())?.is_some_and(|b| b != 1) {
            return Err(ParamError {
                param: "best_of",
                message: "only best_of = 1 is supported".into(),
            });
        }
        // Only the substitution into `top_logprobs` depends on that being absent; the count is
        // checked either way, so the error names the field the client sent.
        if let Some(LogprobsArg::Count(n)) = &self.logprobs {
            let n = whole_number("logprobs", Some(n))?;
            if let Some(n) = n.filter(|&n| !(0..=MAX_TOP_LOGPROBS as i64).contains(&n)) {
                return Err(ParamError {
                    param: "logprobs",
                    message: format!("logprobs must be 0 to {MAX_TOP_LOGPROBS}, got {n}"),
                });
            }
        }
        Ok(())
    }
}

#[derive(Serialize)]
struct TextCompletionResponse {
    id: String,
    object: &'static str,
    created: i64,
    model: String,
    choices: Vec<TextChoice>,
    usage: UsageInfo,
}

#[derive(Serialize)]
struct TextChoice {
    text: String,
    index: usize,
    logprobs: Option<ChatLogprobs>,
    finish_reason: Option<String>,
}

fn text_event(
    cid: &str,
    model: &str,
    created: i64,
    text: &str,
    logprobs: Option<ChatLogprobs>,
    finish: Option<&str>,
) -> Event {
    Event::default()
        .json_data(serde_json::json!({
            "id": cid,
            "object": "text_completion",
            "created": created,
            "model": model,
            "choices": [{
                "text": text,
                "index": 0,
                "logprobs": logprobs,
                "finish_reason": finish,
            }],
        }))
        .expect("strings and numbers always serialize, a non-finite float as null")
}

/// The `stream_options.include_usage` chunk for a text completion: the whole request's `usage`
/// with an empty `choices` array, sent after the finish chunk and before `[DONE]`.
fn text_usage_event(cid: &str, model: &str, created: i64, outcome: &ChatOutcome) -> Event {
    Event::default()
        .json_data(serde_json::json!({
            "id": cid,
            "object": "text_completion",
            "created": created,
            "model": model,
            "choices": [],
            "usage": UsageInfo::from_outcome(outcome),
        }))
        .expect("strings and numbers always serialize, a non-finite float as null")
}

/// Bearer auth for this route is [`require_auth`], layered in front of it by [`build_router`].
pub async fn completions_handler(
    State(state): State<AppState>,
    headers: HeaderMap,
    body: Result<Json<CompletionRequest>, axum::extract::rejection::JsonRejection>,
) -> Response {
    let Json(req) = match body {
        Ok(j) => j,
        // A body the extractor refused keeps the status that says why (413 for an oversize body,
        // 415 for a missing JSON content type); everything else is the `400` an OpenAI client
        // expects, not axum's `422`.
        Err(e) => return body_rejection(e),
    };
    let prompt = match req.validate().and_then(|()| req.prompt_text()) {
        Ok(p) => p,
        Err(e) => return param_error(Some(e.param), e.message),
    };
    let mut params = match GenParams::from_request(&req.sampling_shape()) {
        Ok(p) => p,
        Err(e) => return param_error(Some(e.param), e.message),
    };
    params.max_tokens = clamp_max_tokens(params.max_tokens, max_reply_tokens(&state.cfg));
    params.tenant = request_tenant(&state.cfg, &headers);

    let entry = state.route(&req.model);
    // `logit_bias` ids depend on the model, so they are checked only once it is known — the same
    // check the chat route makes, and for the same reason: the ids are the model's vocabulary.
    if let (false, Some(engine)) = (params.logit_bias.is_empty(), &entry.engine) {
        if let Err(e) = params.check_vocab(engine.vocab_size()) {
            return param_error(Some(e.param), e.message);
        }
    }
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
    let ctx = ReqCtx {
        id: next_req_id(),
        cid: make_id().replacen("chatcmpl-", "cmpl-", 1),
        model_id: entry.id.to_string(),
        created: unix_ts(),
        deadline: request_timeout(&state.cfg).and_then(RequestDeadline::arm),
        keep_alive: sse_keep_alive(&state.cfg),
        stream: req.stream,
        include_usage: req.stream_options.as_ref().is_some_and(|o| o.include_usage),
        stats: state.stats.clone(),
    };

    // Count the prompt BEFORE queueing for a slot, under the same bound the chat route prepares
    // under. An over-long one would otherwise wait for a slot it can never use, and a streamed one
    // would be handed a `200` before the overflow was known. A backend that cannot count a raw
    // prompt answers `None`, and its generator then reports the overflow, which reaches the client
    // as the same `400`.
    let (prompt, counted) = match entry.engine.clone() {
        None => (prompt, Ok(None)),
        Some(engine) => {
            let joined = prepare_bounded(&entry, &ctx, move || {
                let counted = engine.prepare_completion(&prompt);
                (prompt, counted)
            })
            .await;
            match joined {
                Ok(parts) => parts,
                Err(resp) => return *resp,
            }
        }
    };
    let prompt_tokens = counted.as_ref().ok().copied().flatten().map(|(n, _)| n);
    let refused = match counted {
        Err(e) => Some(e),
        // Nothing to continue from. Refused only when the count is known: without one, a model
        // that adds a BOS still has a token to continue from, and the generator reports an empty
        // prompt as this same error.
        Ok(Some((0, _))) => Some(ParamError::empty_prompt().into()),
        Ok(Some((tokens, Some(max)))) if tokens > max => Some(
            ContextLengthExceeded::prompt_too_long(INPUT, max as usize, tokens as usize).into(),
        ),
        Ok(_) => None,
    };

    log_request_start(
        ctx.id,
        RequestStart {
            route: "/v1/completions",
            model: &ctx.model_id,
            messages: 1,
            prompt_chars: prompt.len(),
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
        return error_response(&e, INPUT);
    }

    let echo = req.echo;
    if ctx.stream {
        streaming(entry, prompt, echo, params, ctx).await
    } else {
        non_streaming(entry, prompt, echo, params, ctx).await
    }
}

async fn non_streaming(
    entry: ModelEntry,
    prompt: String,
    echo: bool,
    params: GenParams,
    ctx: ReqCtx,
) -> Response {
    let stats_blk = ctx.stats.clone();
    let want_logprobs = params.logprobs;
    let ran = run_unary(&entry, &ctx, INPUT, move |engine, cancel| {
        let mut text = if echo { prompt.clone() } else { String::new() };
        let mut logprobs = Vec::new();
        let mut tally = ReqTally::new();
        let outcome = engine.complete_with_logprobs(
            &prompt,
            &params,
            cancel,
            &mut |piece| {
                tally.on_text_delta(&stats_blk);
                text.push_str(piece);
            },
            &mut |lp| logprobs.push(lp),
        )?;
        Ok((text, logprobs, outcome, tally))
    })
    .await;
    let ((text, logprobs, outcome, tally), deadline_hit) = match ran {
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
    // A deadline hit is a truncation, as on the chat route: the generator saw only an abort.
    let finish = if deadline_hit {
        Finish::Length
    } else {
        outcome.finish
    };
    let rec = tally.finish(outcome, finish);
    stats.fold_completion(&rec);
    log_request_done(req_id, &model_id, stream, &rec);
    Json(TextCompletionResponse {
        id: cid,
        object: "text_completion",
        created,
        model: model_id,
        choices: vec![TextChoice {
            text,
            index: 0,
            logprobs: want_logprobs.then(|| ChatLogprobs::from_tokens(&logprobs)),
            finish_reason: Some(finish.as_str().into()),
        }],
        usage: UsageInfo::from_outcome(&outcome),
    })
    .into_response()
}

async fn streaming(
    entry: ModelEntry,
    prompt: String,
    echo: bool,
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
        let Some(engine) = job.engine.clone() else {
            job.done.fail("no engine loaded");
            return;
        };
        if echo {
            job.send(text_event(&cid, &model_id, created, &prompt, None, None));
        }
        let mut tally = ReqTally::new();
        let pending_logprobs = std::cell::RefCell::new(Vec::new());
        let res = engine.complete_with_logprobs(
            &prompt,
            &params,
            &job.cancel,
            &mut |piece| {
                tally.on_text_delta(&stats);
                let mut pending = pending_logprobs.borrow_mut();
                let logprobs = if pending.is_empty() {
                    None
                } else {
                    Some(ChatLogprobs::from_tokens(&std::mem::take(&mut *pending)))
                };
                job.send(text_event(&cid, &model_id, created, piece, logprobs, None));
            },
            &mut |lp| pending_logprobs.borrow_mut().push(lp),
        );
        match res {
            Ok(outcome) => {
                let finish = job.finish(outcome.finish);
                let pending_logprobs = pending_logprobs.into_inner();
                let last_logprobs = if pending_logprobs.is_empty() {
                    None
                } else {
                    Some(ChatLogprobs::from_tokens(&pending_logprobs))
                };
                job.send(text_event(
                    &cid,
                    &model_id,
                    created,
                    "",
                    last_logprobs,
                    Some(finish.as_str()),
                ));
                if include_usage {
                    job.send(text_usage_event(&cid, &model_id, created, &outcome));
                }
                let rec = tally.finish(outcome, finish);
                stats.fold_completion(&rec);
                log_request_done(req_id, &model_id, stream, &rec);
                job.done.settled();
            }
            Err(e) => job.fail(&e, INPUT),
        }
    })
    .await
}

#[cfg(test)]
#[path = "completions/completions_tests.rs"]
mod tests;
