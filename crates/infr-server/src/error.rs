//! The OpenAI wording of a [`Failure`]: its status, envelope, `type`, `code` and message, as an
//! HTTP reply or a stream's error frame, and the choice between it and [`crate::anthropic`]'s by
//! path. And [`ParamError`], a generator's refusal of a field.

use std::borrow::Cow;

use axum::{
    Json,
    http::StatusCode,
    response::{IntoResponse, Response, sse::Event},
};

use crate::{ContextLengthExceeded, Failure, FailureKind, anthropic};

/// How the envelope classes a failure.
enum Class {
    /// An `invalid_request_error`: the request is at fault and resending it unchanged will not
    /// help. It carries `param` and `code`, OpenAI's machine-readable reason, each `null` where
    /// there is none.
    Request { code: Option<&'static str> },
    /// A `server_error`, which carries neither: OpenAI's own 5xx bodies do not.
    Server,
}

fn class(kind: &FailureKind) -> Class {
    let code = match kind {
        FailureKind::InvalidParam(_)
        | FailureKind::InvalidBody(_)
        | FailureKind::BodyTooLarge(_)
        | FailureKind::UnsupportedMediaType(_)
        | FailureKind::HostRefused(_) => None,
        FailureKind::ContextLength(_) => Some("context_length_exceeded"),
        FailureKind::Unauthorized => Some("invalid_api_key"),
        FailureKind::ModelNotFound(_) => Some("model_not_found"),
        FailureKind::Timeout(_)
        | FailureKind::ModelLoadFailed(_)
        | FailureKind::ShuttingDown
        | FailureKind::Internal(_) => {
            return Class::Server;
        }
    };
    Class::Request { code }
}

/// The HTTP status of the reply. A stream that has started carries none.
///
/// A body the extractor refused is a `400`, not axum's default `422`, which no OpenAI client
/// expects; an over-long one keeps its `413` and a missing JSON content type its `415`.
pub fn openai_status(kind: &FailureKind) -> StatusCode {
    match kind {
        FailureKind::InvalidParam(_)
        | FailureKind::InvalidBody(_)
        | FailureKind::ContextLength(_) => StatusCode::BAD_REQUEST,
        FailureKind::BodyTooLarge(_) => StatusCode::PAYLOAD_TOO_LARGE,
        FailureKind::UnsupportedMediaType(_) => StatusCode::UNSUPPORTED_MEDIA_TYPE,
        FailureKind::Unauthorized => StatusCode::UNAUTHORIZED,
        FailureKind::HostRefused(_) => StatusCode::FORBIDDEN,
        FailureKind::ModelNotFound(_) => StatusCode::NOT_FOUND,
        FailureKind::Timeout(_) => StatusCode::GATEWAY_TIMEOUT,
        FailureKind::ModelLoadFailed(_) | FailureKind::ShuttingDown => {
            StatusCode::SERVICE_UNAVAILABLE
        }
        FailureKind::Internal(_) => StatusCode::INTERNAL_SERVER_ERROR,
    }
}

/// What the client is told, in the words both APIs share.
pub fn message(kind: &FailureKind) -> Cow<'_, str> {
    match kind {
        FailureKind::InvalidParam(text)
        | FailureKind::InvalidBody(text)
        | FailureKind::BodyTooLarge(text)
        | FailureKind::UnsupportedMediaType(text) => text.as_str().into(),
        FailureKind::Internal(req) => {
            format!("internal server error; the server log has the detail under request id {req}")
                .into()
        }
        FailureKind::ContextLength(counts) => counts.to_string().into(),
        FailureKind::Unauthorized => "missing or invalid Authorization bearer token".into(),
        FailureKind::HostRefused(host) => format!(
            "Host {host:?} is not allowed. Add it to serve.allowed_hosts \
             (INFR_SERVE_ALLOWED_HOSTS), or set that to \"*\" to turn the Host check off."
        )
        .into(),
        FailureKind::ModelNotFound(id) => format!("The model `{id}` does not exist").into(),
        FailureKind::Timeout(stage) => format!("request deadline exceeded while {stage}").into(),
        FailureKind::ModelLoadFailed(err) => format!("model failed to load: {err}").into(),
        FailureKind::ShuttingDown => "server shutting down".into(),
    }
}

/// The OpenAI error envelope — `{"error": {"message": .., "type": ..}}` — that every failure this
/// server reports is wrapped in, whether it leaves as an HTTP body or as an SSE frame.
///
/// This is a WIRE format: clients (the OpenAI SDKs, `curl | jq .error.message`) match on the outer
/// key and on `type`. An `invalid_request_error` adds `param` and `code` on top rather than being a
/// different envelope, so a renamed key cannot reach only some of the responses. Appending them
/// keeps the key order (`message`, `type`, `param`, `code`) the responses have always had;
/// `serde_json`'s `preserve_order` makes that order observable on the wire.
fn body(failure: &Failure) -> serde_json::Value {
    let message = message(&failure.kind);
    let envelope = |ty| serde_json::json!({"error": {"message": message, "type": ty}});
    match class(&failure.kind) {
        Class::Server => envelope("server_error"),
        Class::Request { code } => {
            let mut body = envelope("invalid_request_error");
            body["error"]["param"] = serde_json::json!(failure.param);
            body["error"]["code"] = serde_json::json!(code);
            body
        }
    }
}

/// The failure as an OpenAI client's HTTP reply.
pub fn openai_response(failure: &Failure) -> Response {
    (openai_status(&failure.kind), Json(body(failure))).into_response()
}

/// The failure as the HTTP reply of the API that `path` belongs to, for a layer that answers
/// before a route does.
pub fn response_for(path: &str, failure: &Failure) -> Response {
    if anthropic::serves(path) {
        anthropic::error_response(failure)
    } else {
        openai_response(failure)
    }
}

/// The failure as a terminal SSE error frame: `data: {"error":{...}}`. Distinguishable from a
/// normal `chat.completion.chunk` and from `[DONE]`, so a client can tell a mid-stream failure
/// apart from a clean completion.
pub fn openai_event(failure: &Failure) -> Event {
    Event::default().data(body(failure).to_string())
}

/// OpenAI's own wording, which client-side error mappers match on. Lowering the reply budget is
/// suggested only when the client can.
impl std::fmt::Display for ContextLengthExceeded {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        let Self {
            input,
            maximum,
            prompt_tokens,
            reply,
        } = self;
        write!(
            f,
            "This model's maximum context length is {maximum} tokens. However, "
        )?;
        match reply {
            None => write!(
                f,
                "your {input} resulted in {prompt_tokens} tokens. Please reduce the length of \
                 the {input}."
            ),
            Some(reply) => {
                let or_completion = if reply.can_lower {
                    " or completion"
                } else {
                    ""
                };
                write!(
                    f,
                    "you requested {} tokens ({prompt_tokens} in the {input}, {} in the \
                     completion). Please reduce the length of the {input}{or_completion}.",
                    prompt_tokens + reply.tokens,
                    reply.tokens
                )
            }
        }
    }
}

/// A request field at fault: a `400` `invalid_request_error` naming `param`. NOT a clamp and NOT
/// a panic — see [`GenParams::from_request`](crate::GenParams::from_request).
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
