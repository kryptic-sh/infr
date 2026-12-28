//! `POST /v1/messages`: admission, and the reply that is not streamed.

use axum::{
    Json,
    extract::{State, rejection::JsonRejection},
    http::HeaderMap,
    response::{IntoResponse, Response},
};

use super::{error, history, params, reply, request::MessagesRequest, stream, tools};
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
    let admitted = match admit(&state, &headers, ENDPOINT, asked, read(&req, true)).await {
        Ok(admitted) => admitted,
        Err(failure) => return error::response(&failure),
    };
    let Admitted {
        entry,
        ctx,
        params,
        prompt,
        ready,
        prompt_tokens,
    } = admitted;
    if ctx.stream {
        return stream::reply(entry, ready, prompt_tokens, prompt, params, ctx);
    }
    let stop = params.stop.clone();
    match run_turn(&entry, ready, prompt, params, &ctx, CHAT_INPUT).await {
        Ok(turn) => Json(reply::message(ctx.cid, ctx.model_id, turn, &stop)).into_response(),
        Err(failure) => error::response(&failure),
    }
}

/// What both routes read of a request: its parameters and prompt, or the first fault in its
/// fields.
pub(super) fn read(
    req: &MessagesRequest,
    replies: bool,
) -> Result<(GenParams, ChatPrompt), Failure> {
    let mut tools = tools::parse(req.tools.as_ref(), req.tool_choice.as_ref())?;
    let history = history::history(req.system.as_ref(), &req.messages, &tools)?;
    let unlisted = tools.offer(&history.loaded)?;
    let mut params = params::parse(req, &tools, history.effort, replies)?;
    params.unlisted_tools = unlisted;
    Ok((
        params,
        ChatPrompt {
            messages: history.messages,
            tools: tools.tools,
            tool_choice: tools.choice,
        },
    ))
}
