//! This API's wording of a [`Failure`]: its envelope, error types and messages. The HTTP status
//! is the one [`openai_status`] gives, which the two APIs share.

use std::borrow::Cow;

use axum::{
    Json,
    response::{IntoResponse, Response, sse::Event},
};

use crate::{ContextLengthExceeded, Failure, FailureKind, error};

fn error_type(kind: &FailureKind) -> &'static str {
    match kind {
        FailureKind::InvalidParam(_)
        | FailureKind::InvalidBody(_)
        | FailureKind::UnsupportedMediaType(_)
        | FailureKind::ContextLength(_) => "invalid_request_error",
        FailureKind::BodyTooLarge(_) => "request_too_large",
        FailureKind::Unauthorized => "authentication_error",
        FailureKind::HostRefused(_) => "permission_error",
        FailureKind::ModelNotFound(_) => "not_found_error",
        FailureKind::Timeout(_) => "timeout_error",
        FailureKind::ModelLoadFailed(_) | FailureKind::ShuttingDown => "overloaded_error",
        FailureKind::Internal(_) => "api_error",
    }
}

fn message(failure: &Failure) -> Cow<'_, str> {
    match &failure.kind {
        FailureKind::Unauthorized => "missing or invalid API key: send it in the x-api-key \
                                      header, or as an Authorization bearer token"
            .into(),
        FailureKind::ContextLength(counts) => too_long(counts).into(),
        // A generator's refusal of the reply format names the chat route's field.
        kind @ FailureKind::InvalidParam(_)
            if failure.param.as_deref() == Some("response_format") =>
        {
            format!("output_config.format: {}", error::message(kind)).into()
        }
        kind => error::message(kind),
    }
}

/// Both messages open with the words this API's clients look for to shorten a conversation.
fn too_long(counts: &ContextLengthExceeded) -> String {
    let ContextLengthExceeded {
        maximum,
        prompt_tokens,
        reply,
        ..
    } = counts;
    match reply {
        None => format!("prompt is too long: {prompt_tokens} tokens > {maximum} maximum"),
        Some(reply) => format!(
            "prompt is too long: {prompt_tokens} tokens and a reply of {} > {maximum} maximum",
            reply.tokens
        ),
    }
}

fn body(failure: &Failure) -> serde_json::Value {
    serde_json::json!({
        "type": "error",
        "error": {"type": error_type(&failure.kind), "message": message(failure)},
    })
}

/// The failure as this API's HTTP reply.
pub fn response(failure: &Failure) -> Response {
    (crate::openai_status(&failure.kind), Json(body(failure))).into_response()
}

/// The failure as the `error` event that ends a stream.
pub fn event(failure: &Failure) -> Event {
    Event::default()
        .event("error")
        .json_data(body(failure))
        .expect("strings always serialize")
}
