//! `POST /v1/messages`, not streamed.

use axum::{
    Json,
    extract::{State, rejection::JsonRejection},
    http::HeaderMap,
    response::{IntoResponse, Response},
};

use super::{error, history, params, reply, request::MessagesRequest, tools};
use crate::{
    AppState, Failure, GenParams,
    admit::{Admitted, Asked, Endpoint, admit},
    chat::ChatPrompt,
    oai::CHAT_INPUT,
    refusal::refuse_body,
    turn::run_turn,
};

const ENDPOINT: Endpoint = Endpoint {
    route: super::MESSAGES_PATH,
    input: CHAT_INPUT,
    new_id: super::new_id,
};

/// The key for this route is checked by [`crate::auth::require_auth`], layered in front of it.
pub async fn messages_handler(
    State(state): State<AppState>,
    headers: HeaderMap,
    body: Result<Json<MessagesRequest>, JsonRejection>,
) -> Response {
    let Json(req) = match body {
        Ok(j) => j,
        Err(e) => return error::response(&refuse_body(&state, ENDPOINT.route, e)),
    };
    let asked = Asked {
        model: &req.model,
        stream: req.stream,
        stream_options: None,
    };
    let admitted = match admit(&state, &headers, ENDPOINT, asked, parse(&req)).await {
        Ok(admitted) => admitted,
        Err(failure) => return error::response(&failure),
    };
    let Admitted {
        entry,
        ctx,
        params,
        prompt,
        ready,
    } = admitted;
    let stop = params.stop.clone();
    match run_turn(&entry, ready, prompt, params, &ctx).await {
        Ok(turn) => Json(reply::message(ctx.cid, ctx.model_id, turn, &stop)).into_response(),
        Err(failure) => error::response(&failure),
    }
}

/// The parameters and prompt of `req`, or the first fault in its fields.
fn parse(req: &MessagesRequest) -> Result<(GenParams, ChatPrompt), Failure> {
    if req.stream {
        return Err(Failure::invalid_param(
            "stream",
            "stream: true is not supported by this server yet on /v1/messages".into(),
        ));
    }
    read(req, true)
}

/// What both routes read of a request.
pub(super) fn read(
    req: &MessagesRequest,
    replies: bool,
) -> Result<(GenParams, ChatPrompt), Failure> {
    let tools = tools::parse(req.tools.as_ref(), req.tool_choice.as_ref())?;
    let history = history::history(req.system.as_ref(), &req.messages)?;
    let params = params::parse(req, &tools, history.effort, replies)?;
    Ok((
        params,
        ChatPrompt {
            messages: history.messages,
            tools: tools.tools,
            tool_choice: tools.choice,
        },
    ))
}
