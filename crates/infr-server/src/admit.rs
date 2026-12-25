//! The one way a generation request is admitted, between a route's parsing of its fields and its
//! generation: limits, the routed model, preparation, the arrival line, and the count and log line
//! of a refusal. A route says what it is ([`Endpoint`]) and what its prompt is ([`Prompt`]); the
//! order of the steps is [`admit()`]'s. The slot comes after, in [`crate::runner`].

use super::*;

/// What a route is, as far as admission needs it.
pub struct Endpoint {
    /// The path, which the log names.
    pub route: &'static str,
    /// The request field the prompt comes from, which its errors name.
    pub input: &'static str,
    /// Makes a reply's id.
    pub new_id: fn() -> String,
}

/// What admission reads of a request beside its parsed form, refused or not.
pub struct Asked<'a> {
    /// The request's `model`, as sent.
    pub model: &'a str,
    pub stream: bool,
    pub stream_options: Option<&'a StreamOptions>,
}

/// The prompt of one request, as its route parsed it.
pub trait Prompt: Send + 'static {
    /// What preparation hands to generation.
    type Ready: Send + 'static;

    /// The messages and the prompt's bytes, for the arrival line.
    fn size(&self) -> (usize, usize);

    /// Ready and count the prompt on `engine`; `None` where the backend cannot before generating.
    fn prepare(
        &self,
        engine: &dyn ChatGenerator,
        params: &GenParams,
    ) -> anyhow::Result<Option<Counted<Self::Ready>>>;

    /// The fault of a prompt of `tokens` tokens, other than not fitting.
    fn count_fault(&self, _tokens: u32) -> Option<ParamError> {
        None
    }
}

/// A prompt that is only counted: one that does not fit is counted like any other, as the count
/// is what a client shortens it by.
pub struct CountOnly<P>(pub P);

impl<P: Prompt> Prompt for CountOnly<P> {
    type Ready = P::Ready;

    fn size(&self) -> (usize, usize) {
        self.0.size()
    }

    fn prepare(
        &self,
        engine: &dyn ChatGenerator,
        params: &GenParams,
    ) -> anyhow::Result<Option<Counted<P::Ready>>> {
        let counted = self.0.prepare(engine, params)?;
        Ok(counted.map(|c| Counted { max: None, ..c }))
    }
}

/// What [`count_tokens`] returns: the prompt's token count, plus the request id and routed
/// model for route-specific warnings.
pub struct CountedPrompt {
    pub input_tokens: u32,
    pub req_id: u64,
    pub model_id: String,
}

/// Count the prompt's tokens without generating: admit and prepare it with no context ceiling,
/// mark the request answered, and return its prompt token count.
pub async fn count_tokens(
    state: &AppState,
    headers: &HeaderMap,
    endpoint: Endpoint,
    model: &str,
    parsed: Result<(GenParams, crate::chat::ChatPrompt), Failure>,
) -> Result<CountedPrompt, Failure> {
    let asked = Asked {
        model,
        stream: false,
        stream_options: None,
    };
    let parsed = parsed.map(|(params, prompt)| (params, CountOnly(prompt)));
    let Admitted { ctx, ready, .. } = admit(state, headers, endpoint, asked, parsed).await?;
    let Some(ready) = ready else {
        ctx.count.failed();
        tracing::error!(req = ctx.id, "this model's backend cannot count a prompt");
        return Err(Failure::internal(ctx.id));
    };
    ctx.count.answered();
    tracing::info!(
        req = ctx.id,
        prompt_tokens = ready.prompt_tokens,
        "tokens counted"
    );
    Ok(CountedPrompt {
        input_tokens: ready.prompt_tokens,
        req_id: ctx.id,
        model_id: ctx.model_id,
    })
}

/// A counted prompt.
pub struct Counted<T> {
    pub tokens: u32,
    /// The longest prompt the model accepts, where it is known.
    pub max: Option<u32>,
    /// The request fields preparation left out, which the model cannot follow.
    pub ignored_fields: Vec<&'static str>,
    pub ready: T,
}

/// A request that may queue for a slot.
pub struct Admitted<P: Prompt> {
    pub entry: ModelEntry,
    pub ctx: ReqCtx,
    pub params: GenParams,
    pub prompt: P,
    /// `None` where nothing was prepared.
    pub ready: Option<P::Ready>,
    /// The prompt's tokens as preparation counted them; `None` where it did not.
    pub prompt_tokens: Option<u32>,
}

/// Admit the request `parsed`, the route's reading of its fields or the fault it found in them.
/// A failure is already counted and logged, and is the caller's to word.
pub async fn admit<P: Prompt>(
    state: &AppState,
    headers: &HeaderMap,
    endpoint: Endpoint,
    asked: Asked<'_>,
    parsed: Result<(GenParams, P), Failure>,
) -> Result<Admitted<P>, Failure> {
    let refused = |failure| refuse(state, endpoint.route, asked.model, failure);
    let (mut params, prompt) = parsed.map_err(refused)?;
    // Cap an absurd explicit budget so one request can't pin a slot forever. Unset stays unset.
    params.max_tokens = clamp_max_tokens(params.max_tokens, max_reply_tokens(&state.cfg));
    params.tenant = request_tenant(&state.cfg, headers);
    params.session = params.session.or_else(|| request_session(headers));

    // Route to the hosted model named in the request (exact id), else the default (first) entry.
    // The response `model` field echoes the entry ACTUALLY served, not the raw request string, so a
    // client that omitted/mis-named the model sees which one answered.
    let entry = state.route(asked.model);
    check_against_model(&params, &entry).map_err(|e| refused(e.into()))?;
    let id = next_req_id();
    let ctx = ReqCtx {
        id,
        cid: (endpoint.new_id)(),
        model_id: entry.id.to_string(),
        created: unix_ts(),
        // Resolved and armed HERE, once, so preparation, slot queueing and generation share one
        // wall-clock budget and nothing reaches for the config from inside a blocking task.
        // `None` (the default) = no deadline.
        deadline: request_timeout(&state.cfg).and_then(RequestDeadline::arm),
        queue_deadline: queue_timeout(&state.cfg).and_then(RequestDeadline::arm),
        keep_alive: sse_keep_alive(&state.cfg),
        stream: asked.stream,
        include_usage: asked.stream_options.is_some_and(|o| o.include_usage),
        count: RequestCount::with_model(
            id,
            endpoint.route,
            entry.id.clone(),
            state.stats.clone(),
            entry.stats.clone(),
        ),
        // The idle-exit lease this request's generation holds, taken here where the context is
        // built; `None` when `serve.idle_exit_secs` is 0.
        activity: state
            .activity
            .as_ref()
            .and_then(|activity| activity.enter()),
    };

    // Prepare the request before queueing for a slot and before a stream's `200`: the arrival
    // line gets the real prompt count, and an over-long or unservable request is refused here
    // instead of after it waited for a slot (or, streamed, as an error frame after a `200`).
    let (prompt, params, counted) = match entry.resident_engine() {
        None => (prompt, params, Ok(None)),
        Some(engine) => {
            prepare_bounded(&entry, &ctx, move || {
                let counted = prompt.prepare(&*engine, &params);
                (prompt, params, counted)
            })
            .await?
        }
    };
    let prompt_tokens = counted
        .as_ref()
        .ok()
        .and_then(|c| c.as_ref().map(|c| c.tokens));
    if let Ok(Some(counted)) = &counted {
        for field in &counted.ignored_fields {
            entry.warn_ignored(field);
        }
    }
    let checked = counted.and_then(|counted| {
        let Some(Counted {
            tokens, max, ready, ..
        }) = counted
        else {
            return Ok(None);
        };
        if let Some(fault) = prompt.count_fault(tokens) {
            return Err(fault.into());
        }
        if let Some(max) = max.filter(|&max| tokens > max) {
            return Err(ContextLengthExceeded::prompt_too_long(
                endpoint.input,
                max as usize,
                tokens as usize,
            )
            .into());
        }
        Ok(Some(ready))
    });
    let (messages, prompt_chars) = prompt.size();
    log_request_start(
        ctx.id,
        RequestStart {
            route: endpoint.route,
            model: &ctx.model_id,
            messages,
            prompt_chars,
            prompt_tokens,
            max_tokens: params.max_tokens,
            stream: ctx.stream,
        },
    );
    match checked {
        Ok(ready) => Ok(Admitted {
            entry,
            ctx,
            params,
            prompt,
            ready,
            prompt_tokens,
        }),
        Err(e) => {
            ctx.count.failed();
            log_unprepared(ctx.id, endpoint.input, &e);
            Err(Failure::from_error(&e, endpoint.input, ctx.id))
        }
    }
}
