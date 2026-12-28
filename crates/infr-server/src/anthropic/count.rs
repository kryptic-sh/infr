//! `POST /v1/messages/count_tokens`: a request admitted and prepared as `/v1/messages` does it,
//! answered with its prompt's tokens and never generated.

use axum::{
    Json,
    extract::{State, rejection::JsonRejection},
    http::HeaderMap,
    response::{IntoResponse, Response},
};

use super::{error, messages, request::MessagesRequest};
use crate::{
    AppState,
    admit::{Endpoint, count_tokens},
    oai::CHAT_INPUT,
    refusal::refuse_body,
};

const ENDPOINT: Endpoint = Endpoint {
    route: "/v1/messages/count_tokens",
    input: CHAT_INPUT,
    new_id: super::new_id,
};

/// The key for this route is checked by [`crate::auth::require_auth`], layered in front of it.
pub async fn count_tokens_handler(
    State(state): State<AppState>,
    headers: HeaderMap,
    body: Result<Json<MessagesRequest>, JsonRejection>,
) -> Response {
    let Json(req) = match body {
        Ok(j) => j,
        Err(e) => return error::response(&refuse_body(&state, ENDPOINT.route, e)),
    };
    match count_tokens(
        &state,
        &headers,
        ENDPOINT,
        &req.model,
        messages::read(&req, false),
    )
    .await
    {
        Ok(counted) => {
            Json(serde_json::json!({"input_tokens": counted.input_tokens})).into_response()
        }
        Err(failure) => error::response(&failure),
    }
}
