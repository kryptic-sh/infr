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
    AppState, ChatGenerator, Failure, GenParams, PreparedRequest,
    admit::{Admitted, Asked, Counted, Endpoint, Prompt, admit},
    chat::ChatPrompt,
    oai::CHAT_INPUT,
    refusal::refuse_body,
};

const ENDPOINT: Endpoint = Endpoint {
    route: "/v1/messages/count_tokens",
    input: CHAT_INPUT,
    new_id: super::new_id,
};

/// A prompt that is only counted: one that does not fit is counted like any other, as the count
/// is what a client shortens it by.
struct CountOnly(ChatPrompt);

impl Prompt for CountOnly {
    type Ready = PreparedRequest;

    fn size(&self) -> (usize, usize) {
        self.0.size()
    }

    fn prepare(
        &self,
        engine: &dyn ChatGenerator,
        params: &GenParams,
    ) -> anyhow::Result<Option<Counted<PreparedRequest>>> {
        let counted = self.0.prepare(engine, params)?;
        Ok(counted.map(|c| Counted { max: None, ..c }))
    }
}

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
    let asked = Asked {
        model: &req.model,
        stream: false,
        stream_options: None,
    };
    let parsed = messages::read(&req, false).map(|(params, prompt)| (params, CountOnly(prompt)));
    let Admitted { ctx, ready, .. } = match admit(&state, &headers, ENDPOINT, asked, parsed).await {
        Ok(admitted) => admitted,
        Err(failure) => return error::response(&failure),
    };
    let Some(ready) = ready else {
        ctx.count.failed();
        tracing::error!(req = ctx.id, "this model's backend cannot count a prompt");
        return error::response(&Failure::internal(ctx.id));
    };
    ctx.count.answered();
    tracing::info!(
        req = ctx.id,
        prompt_tokens = ready.prompt_tokens,
        "tokens counted"
    );
    Json(serde_json::json!({"input_tokens": ready.prompt_tokens})).into_response()
}
