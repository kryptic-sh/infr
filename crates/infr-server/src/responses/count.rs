//! `POST /v1/responses/input_tokens`: a request admitted and prepared as `/v1/responses` does
//! it, answered with its prompt's token count without generating.

use axum::{
    Json,
    extract::{State, rejection::JsonRejection},
    http::HeaderMap,
    response::{IntoResponse, Response},
};

use super::{INPUT_FIELD, create, request::ResponsesRequest};
use crate::{
    AppState,
    admit::{Endpoint, count_tokens},
    openai_response,
    refusal::refuse_body,
};

const ENDPOINT: Endpoint = Endpoint {
    route: super::INPUT_TOKENS_PATH,
    input: INPUT_FIELD,
    new_id: super::new_id,
};

/// Bearer auth for this route is [`crate::auth::require_auth`], layered in front of it by
/// [`crate::build_router`].
pub async fn input_tokens_handler(
    State(state): State<AppState>,
    headers: HeaderMap,
    body: Result<Json<ResponsesRequest>, JsonRejection>,
) -> Response {
    let Json(req) = match body {
        Ok(j) => j,
        Err(e) => return openai_response(&refuse_body(&state, ENDPOINT.route, e)),
    };
    let (parsed, dropped) = match create::read(&req, false) {
        Ok((params, prompt, dropped)) => (Ok((params, prompt)), dropped),
        Err(failure) => (Err(failure), Vec::new()),
    };
    match count_tokens(&state, &headers, ENDPOINT, &req.model, parsed).await {
        Ok(counted) => {
            create::warn_dropped_hosted(counted.req_id, &counted.model_id, &dropped);
            Json(serde_json::json!({
                "object": "response.input_tokens",
                "input_tokens": counted.input_tokens,
            }))
            .into_response()
        }
        Err(failure) => openai_response(&create::map_failure(failure)),
    }
}
