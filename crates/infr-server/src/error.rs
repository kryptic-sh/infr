//! The OpenAI error envelope: how each failure is shaped and which status it gets.

use axum::{
    Json,
    extract::rejection::JsonRejection,
    http::StatusCode,
    response::{IntoResponse, Response, sse::Event},
};

use crate::ContextLengthExceeded;

/// The OpenAI error envelope — `{"error": {"message": .., "type": ..}}` — that every failure this
/// server reports is wrapped in, whether it leaves as an HTTP body or as an SSE frame.
///
/// This is a WIRE format: clients (the OpenAI SDKs, `curl | jq .error.message`) match on the outer
/// key and on `type`. An `invalid_request_error` adds `param` and `code` on top rather than being a
/// different envelope, so a renamed key cannot reach only some of the responses.
pub fn error_body(msg: &str, ty: &str) -> serde_json::Value {
    serde_json::json!({"error": {"message": msg, "type": ty}})
}

/// A terminal SSE error frame: `data: {"error":{...}}`. Distinguishable from a normal
/// `chat.completion.chunk` and from `[DONE]`, so a client can tell a mid-stream failure apart from
/// a clean completion.
pub fn sse_error_event(body: &serde_json::Value) -> Event {
    Event::default().data(body.to_string())
}

pub fn json_error(status: StatusCode, msg: String) -> Response {
    (status, Json(error_body(&msg, "server_error"))).into_response()
}

/// An `invalid_request_error` — the request is at fault and resending it unchanged will not help.
/// `param` names the offending field and `code` is OpenAI's machine-readable reason, where there
/// is one (`null` otherwise).
///
/// The fields on top of the shared [`error_body`] are `param` and `code`, deliberately absent from
/// the server-error responses rather than emitted as nulls there: `param` only means something when
/// a specific request field is at fault, and OpenAI's own 5xx bodies carry neither. `code` is
/// present even when null because SDKs read `error.code` on a 4xx. Appending them keeps the key
/// order (`message`, `type`, `param`, `code`) the responses have always had; `serde_json`'s
/// `preserve_order` makes that order observable on the wire.
pub fn invalid_request(
    status: StatusCode,
    param: Option<&str>,
    code: Option<&str>,
    msg: String,
) -> Response {
    (status, Json(invalid_request_body(param, code, &msg))).into_response()
}

/// The body of [`invalid_request`], for the SSE error frame as well as the HTTP response.
fn invalid_request_body(param: Option<&str>, code: Option<&str>, msg: &str) -> serde_json::Value {
    let mut body = error_body(msg, "invalid_request_error");
    body["error"]["param"] = serde_json::json!(param);
    body["error"]["code"] = serde_json::json!(code);
    body
}

/// The over-long-prompt error, identical on both paths: a `400` body, or a streamed error frame.
/// `input` is the request field the prompt came from — `messages`, or a raw completion's `prompt`.
fn context_length_body(c: &ContextLengthExceeded, input: &str) -> serde_json::Value {
    invalid_request_body(Some(input), Some("context_length_exceeded"), &c.message)
}

/// The `400` body for a generator error that is the request's fault — an over-long prompt, or a
/// [`ParamError`] the generator could not honour — or `None` for a failure of the server's own.
/// `input` is as for [`context_length_body`].
pub fn request_error_body(e: &anyhow::Error, input: &str) -> Option<serde_json::Value> {
    if let Some(c) = e.downcast_ref::<ContextLengthExceeded>() {
        return Some(context_length_body(c, input));
    }
    e.downcast_ref::<ParamError>()
        .map(|p| invalid_request_body(Some(p.param), None, &p.message))
}

/// A generator error as an HTTP response: its typed body with a `400`, else a `500`.
pub fn error_response(e: &anyhow::Error, input: &str) -> Response {
    match request_error_body(e, input) {
        Some(body) => (StatusCode::BAD_REQUEST, Json(body)).into_response(),
        None => json_error(StatusCode::INTERNAL_SERVER_ERROR, e.to_string()),
    }
}

/// A body the JSON extractor refused. Malformed JSON and wrong field types are a `400` (not axum's
/// default `422`, which no OpenAI client expects); a body over the size limit keeps its `413` and a
/// missing JSON content type its `415`, because those say something a client can fix differently.
pub fn body_rejection(e: JsonRejection) -> Response {
    let status = match e.status() {
        s @ (StatusCode::PAYLOAD_TOO_LARGE | StatusCode::UNSUPPORTED_MEDIA_TYPE) => s,
        _ => StatusCode::BAD_REQUEST,
    };
    invalid_request(status, None, None, e.body_text())
}

/// OpenAI-shaped 400 for a bad request parameter (`invalid_request_error`, with the offending
/// `param` named). NOT a clamp and NOT a panic — see
/// [`GenParams::from_request`](crate::GenParams::from_request).
pub fn param_error(param: Option<&str>, msg: String) -> Response {
    invalid_request(StatusCode::BAD_REQUEST, param, None, msg)
}

/// An OpenAI-shaped 400: `{"error":{"message":..,"type":"invalid_request_error","param":..}}`.
///
/// Also an error a [`ChatGenerator`](crate::ChatGenerator) returns (as the `anyhow` error) for a
/// request it cannot honour — a `response_format` schema its grammar engine rejects, a constraint
/// its backend cannot apply: the server answers it as this `400` (a terminal error frame when
/// streaming), not a `500`.
#[derive(Debug, Clone, PartialEq)]
pub struct ParamError {
    pub param: &'static str,
    pub message: String,
}

impl std::fmt::Display for ParamError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(&self.message)
    }
}

impl std::error::Error for ParamError {}

impl ParamError {
    /// A `/v1/completions` prompt that comes to no tokens at all — empty text on a model that adds
    /// no BOS — which leaves the model nothing to continue from.
    pub fn empty_prompt() -> Self {
        Self {
            param: "prompt",
            message: "prompt is empty; send at least one token of text".into(),
        }
    }
}
