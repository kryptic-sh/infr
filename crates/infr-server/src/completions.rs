//! `POST /v1/completions` — the legacy OpenAI text-completion endpoint: a raw prompt continued as
//! text, with no chat template. This is what FIM (`<|fim_prefix|>…`) clients and plain
//! autocompletion use.

use super::*;

/// Why a token-id prompt is refused. OpenAI's legacy route accepts `[1, 2, 3]`, this one takes
/// text only, because the raw path hands the backend a string.
const TOKEN_ARRAY: &str = "token-array prompts are not supported; send the prompt as text";

/// The request field a raw completion's prompt comes from, which its prompt errors name.
const INPUT: &str = "prompt";

const ENDPOINT: Endpoint = Endpoint {
    route: "/v1/completions",
    input: INPUT,
    new_id: || make_id().replacen("chatcmpl-", "cmpl-", 1),
};

/// A raw completion's prompt.
struct TextPrompt(String);

impl Prompt for TextPrompt {
    type Ready = PreparedRequest;

    fn size(&self) -> (usize, usize) {
        (1, self.0.len())
    }

    /// A backend that cannot count a raw prompt answers `None`, and its generator then reports an
    /// overflow, which reaches the client as the same `400`.
    fn prepare(
        &self,
        engine: &dyn ChatGenerator,
        _params: &GenParams,
    ) -> anyhow::Result<Option<Counted<PreparedRequest>>> {
        Ok(engine.prepare_completion(&self.0)?.map(|p| Counted {
            tokens: p.prompt_tokens,
            max: p.context_length,
            ignored_fields: p.ignored_fields.clone(),
            ready: p,
        }))
    }

    /// Nothing to continue from. Refused only when the count is known: without one, a model that
    /// adds a BOS still has a token to continue from, and the generator reports an empty prompt as
    /// this same error.
    fn count_fault(&self, tokens: u32) -> Option<ParamError> {
        (tokens == 0).then(ParamError::empty_prompt)
    }
}

/// A `/v1/completions` request (OpenAI's legacy wire format). Unknown fields are ignored, as on the
/// chat route — `user` among them, which OpenAI clients send routinely.
#[derive(Debug, Deserialize)]
pub struct CompletionRequest {
    #[serde(default, deserialize_with = "null_is_default")]
    model: String,
    #[serde(default)]
    prompt: serde_json::Value,
    #[serde(default)]
    suffix: Option<serde_json::Value>,
    #[serde(default, deserialize_with = "null_is_default")]
    stream: bool,
    #[serde(default, deserialize_with = "null_is_default")]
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
            parallel_tool_calls: None,
            reasoning_effort: None,
            chat_template_kwargs: None,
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
            stream_options: self.stream_options.clone(),
            response_format: None,
            functions: None,
            function_call: None,
            modalities: None,
            audio: None,
            web_search_options: None,
            moderation: None,
            prompt_cache_key: None,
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
    /// As [`CompletionChoice::context_full`].
    #[serde(skip_serializing_if = "std::ops::Not::not")]
    context_full: bool,
}

fn text_event(
    cid: &str,
    model: &str,
    created: i64,
    text: &str,
    logprobs: Option<ChatLogprobs>,
    finish: Option<Finish>,
) -> Event {
    let mut choice = serde_json::json!({
        "text": text,
        "index": 0,
        "logprobs": logprobs,
        "finish_reason": finish.map(Finish::as_str),
    });
    if finish == Some(Finish::ContextFull) {
        choice["context_full"] = true.into();
    }
    Event::default()
        .json_data(serde_json::json!({
            "id": cid,
            "object": "text_completion",
            "created": created,
            "model": model,
            "choices": [choice],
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
        prompt: TextPrompt(prompt),
        ready,
        ..
    } = admitted;

    let echo = req.echo;
    if ctx.stream {
        streaming(entry, ready, prompt, echo, params, ctx).await
    } else {
        non_streaming(entry, ready, prompt, echo, params, ctx).await
    }
}

/// The parameters and prompt of `req`, or the first fault in its fields.
fn parse(req: &CompletionRequest) -> Result<(GenParams, TextPrompt), Failure> {
    req.validate()?;
    let prompt = req.prompt_text()?;
    let params = GenParams::from_request(&req.sampling_shape())?;
    Ok((params, TextPrompt(prompt)))
}

async fn non_streaming(
    entry: ModelEntry,
    prepared: Option<PreparedRequest>,
    prompt: String,
    echo: bool,
    params: GenParams,
    ctx: ReqCtx,
) -> Response {
    let stats_blk = ctx.count.stats.clone();
    let want_logprobs = params.logprobs;
    let ran = run_unary(&entry, &ctx, INPUT, move |engine, cancel| {
        let mut text = if echo { prompt.clone() } else { String::new() };
        let mut logprobs = Vec::new();
        let mut tally = ReqTally::new();
        let outcome = complete(
            engine,
            prepared,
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
        Err(failure) => return openai_response(&failure),
    };
    // A deadline hit is a truncation, as on the chat route: the generator saw only an abort.
    let finish = if deadline_hit {
        outcome.finish.after_deadline()
    } else {
        outcome.finish
    };
    ctx.settle(&tally, outcome, finish);
    let ReqCtx {
        cid,
        model_id,
        created,
        ..
    } = ctx;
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
            context_full: finish == Finish::ContextFull,
        }],
        usage: UsageInfo::from_outcome(&outcome),
    })
    .into_response()
}

async fn streaming(
    entry: ModelEntry,
    prepared: Option<PreparedRequest>,
    prompt: String,
    echo: bool,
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
        let Some(engine) = job.engine.clone() else {
            job.done.fail("no engine loaded");
            return;
        };
        if echo {
            job.send(text_event(cid, model_id, created, &prompt, None, None));
        }
        let mut tally = ReqTally::new();
        let pending_logprobs = std::cell::RefCell::new(Vec::new());
        let res = complete(
            &*engine,
            prepared,
            &prompt,
            &params,
            &job.cancel,
            &mut |piece| {
                tally.on_text_delta(&count.stats);
                let mut pending = pending_logprobs.borrow_mut();
                let logprobs = if pending.is_empty() {
                    None
                } else {
                    Some(ChatLogprobs::from_tokens(&std::mem::take(&mut *pending)))
                };
                job.send(text_event(cid, model_id, created, piece, logprobs, None));
            },
            &mut |lp| pending_logprobs.borrow_mut().push(lp),
        );
        match res {
            Ok(outcome) => {
                let finish = job.finish(outcome.finish);
                job.settle(&own, &tally, outcome, finish);
                let pending_logprobs = pending_logprobs.into_inner();
                let last_logprobs = if pending_logprobs.is_empty() {
                    None
                } else {
                    Some(ChatLogprobs::from_tokens(&pending_logprobs))
                };
                job.send(text_event(
                    cid,
                    model_id,
                    created,
                    "",
                    last_logprobs,
                    Some(finish),
                ));
                if include_usage {
                    job.send(text_usage_event(cid, model_id, created, &outcome));
                }
                job.done.settled();
            }
            Err(e) => job.fail(&e, INPUT),
        }
    })
    .await
}

#[cfg(test)]
#[path = "completions_tests.rs"]
mod tests;
