//! `POST /v1/responses`: admission and plain or streamed generation.

use axum::{
    Json,
    extract::{State, rejection::JsonRejection},
    http::HeaderMap,
    response::{IntoResponse, Response},
};

use super::{INPUT_FIELD, history, params, reply, request::ResponsesRequest, stream, tools};
use crate::{
    AppState, Failure, GenParams,
    admit::{Admitted, Asked, Endpoint, admit},
    chat::ChatPrompt,
    openai_response,
    refusal::refuse_body,
    turn::run_turn,
};

const ENDPOINT: Endpoint = Endpoint {
    route: super::RESPONSES_PATH,
    input: INPUT_FIELD,
    new_id: super::new_id,
};

/// Bearer auth for this route is [`crate::auth::require_auth`], layered in front of it by
/// [`crate::build_router`].
pub async fn responses_handler(
    State(state): State<AppState>,
    headers: HeaderMap,
    body: Result<Json<ResponsesRequest>, JsonRejection>,
) -> Response {
    let Json(req) = match body {
        Ok(j) => j,
        Err(e) => return openai_response(&refuse_body(&state, ENDPOINT.route, e)),
    };
    let asked = Asked {
        model: &req.model,
        stream: req.stream,
        stream_options: None,
    };
    let (parsed, dropped_hosted) = match read(&req, true) {
        Ok((params, prompt, dropped)) => (Ok((params, prompt)), dropped),
        Err(failure) => (Err(failure), Vec::new()),
    };
    let admitted = match admit(&state, &headers, ENDPOINT, asked, parsed).await {
        Ok(admitted) => admitted,
        Err(failure) => return openai_response(&map_failure(failure)),
    };
    let Admitted {
        entry,
        ctx,
        params,
        prompt,
        ready,
        ..
    } = admitted;
    warn_dropped_hosted(ctx.id, &ctx.model_id, &dropped_hosted);
    let parallel_tool_calls = !params.single_tool_call;
    if ctx.stream {
        return stream::reply(entry, ready, prompt, params, ctx, parallel_tool_calls);
    }
    let custom_tools = params.custom_tools.clone();
    match run_turn(&entry, ready, prompt, params, &ctx, INPUT_FIELD).await {
        Ok(turn) => Json(reply::response(
            ctx,
            turn,
            parallel_tool_calls,
            &custom_tools,
        ))
        .into_response(),
        Err(failure) => openai_response(&map_failure(failure)),
    }
}

pub(super) fn read(
    req: &ResponsesRequest,
    replies: bool,
) -> Result<(GenParams, ChatPrompt, Vec<String>), Failure> {
    let mut params = params::parse(req, replies)?;
    let tools = tools::parse(req.tools.as_ref(), req.tool_choice.as_ref())?;
    params.custom_tools = tools.custom_tools;
    let messages = history::history(req.instructions.as_ref(), req.input.as_ref())?;
    Ok((
        params,
        ChatPrompt {
            messages,
            tools: tools.tools,
            tool_choice: tools.choice,
        },
        tools.dropped_hosted,
    ))
}

pub(super) fn warn_dropped_hosted(req: u64, model: &str, dropped: &[String]) {
    for kind in dropped {
        tracing::warn!(
            req,
            model,
            tool_type = %kind,
            "dropped unsupported hosted tool from /v1/responses request"
        );
    }
}

pub(super) fn map_failure(mut failure: Failure) -> Failure {
    if failure.param.as_deref() == Some("response_format") {
        failure.param = Some("text.format".into());
    }
    failure
}
