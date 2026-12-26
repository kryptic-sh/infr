//! Why a request failed: the facts, which [`crate::error`] words.

use axum::{extract::rejection::JsonRejection, http::StatusCode};

use crate::{ContextLengthExceeded, ParamError};

/// What went wrong, with what is needed to tell the client.
#[derive(Debug)]
pub enum FailureKind {
    /// A request field the server cannot honour, and why.
    InvalidParam(String),
    /// A body the JSON extractor refused for neither of the two reasons below, in its words.
    InvalidBody(String),
    BodyTooLarge(String),
    /// A body without a JSON content type.
    UnsupportedMediaType(String),
    /// A prompt, or a prompt and its reply, that does not fit the context.
    ContextLength(ContextLengthExceeded),
    Unauthorized,
    /// A `Host` that `serve.allowed_hosts` does not admit.
    HostRefused(String),
    /// The id no hosted model has.
    ModelNotFound(String),
    /// The request's deadline passed before it generated, while it was doing this.
    Timeout(&'static str),
    ShuttingDown,
    /// A failure of the server's own.
    Internal(String),
}

/// What a log line holds of an error: of a [`ParamError`] the field alone, of any other the
/// error with its causes.
#[derive(Default)]
pub struct Logged {
    pub param: Option<&'static str>,
    pub error: Option<String>,
}

impl Logged {
    pub fn of(e: &anyhow::Error) -> Self {
        match e.downcast_ref::<ParamError>() {
            Some(p) => Self {
                param: Some(p.param),
                error: None,
            },
            None => Self {
                param: None,
                error: Some(format!("{e:#}")),
            },
        }
    }
}

/// One failed request, as every layer and route hands it on.
#[derive(Debug)]
pub struct Failure {
    pub kind: FailureKind,
    /// The request field at fault, where one is.
    pub param: Option<String>,
}

impl Failure {
    fn naming(self, param: &str) -> Self {
        Self {
            param: Some(param.into()),
            ..self
        }
    }

    /// A generator's error: the request's fault when it is a [`ContextLengthExceeded`] or a
    /// [`ParamError`], however much context was added to it, else the server's own. `input` is
    /// the request field the prompt came from: `messages`, or a raw completion's `prompt`.
    pub fn from_error(e: &anyhow::Error, input: &str) -> Self {
        if let Some(c) = e.downcast_ref::<ContextLengthExceeded>() {
            Self::context_length(c.clone(), input)
        } else if let Some(p) = e.downcast_ref::<ParamError>() {
            Self::invalid_param(p.param, p.message.clone())
        } else {
            Self::internal(e.to_string())
        }
    }

    pub fn context_length(counts: ContextLengthExceeded, input: &str) -> Self {
        Self::from(FailureKind::ContextLength(counts)).naming(input)
    }

    pub fn invalid_param(param: &str, message: String) -> Self {
        Self::from(FailureKind::InvalidParam(message)).naming(param)
    }

    pub fn model_not_found(id: &str) -> Self {
        Self::from(FailureKind::ModelNotFound(id.into())).naming("model")
    }

    pub fn internal(message: impl Into<String>) -> Self {
        FailureKind::Internal(message.into()).into()
    }
}

impl From<ParamError> for Failure {
    fn from(p: ParamError) -> Self {
        Self::invalid_param(p.param, p.message)
    }
}

/// A failure that names no request field.
impl From<FailureKind> for Failure {
    fn from(kind: FailureKind) -> Self {
        Self { kind, param: None }
    }
}

/// A body over the size limit and a missing JSON content type are kinds of their own, as a client
/// fixes them differently; malformed JSON and wrong field types share one.
impl From<JsonRejection> for Failure {
    fn from(e: JsonRejection) -> Self {
        let kind = match e.status() {
            StatusCode::PAYLOAD_TOO_LARGE => FailureKind::BodyTooLarge,
            StatusCode::UNSUPPORTED_MEDIA_TYPE => FailureKind::UnsupportedMediaType,
            _ => FailureKind::InvalidBody,
        };
        kind(e.body_text()).into()
    }
}

#[cfg(test)]
#[path = "failure_tests.rs"]
mod tests;
