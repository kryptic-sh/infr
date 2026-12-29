//! A request a generation route refuses before generating: how it is counted, logged and
//! answered.
//!
//! A refusal for a field's fault is logged by the field's name, without any error text that can
//! quote the request.

use axum::extract::rejection::JsonRejection;

use crate::{
    AppState, ContextLengthExceeded, Failure, FailureKind, Logged, openai_status,
    stats::next_req_id,
};

/// Refuse the request on `route` with `failure`, a fault of one of its fields. `model` is the
/// request's `model`.
pub fn refuse(state: &AppState, route: &str, model: &str, failure: Failure) -> Failure {
    let entry = state.route(model);
    state.stats.fold_failure();
    entry.stats.fold_failure();
    tracing::warn!(
        req = next_req_id(),
        route,
        model = &*entry.id,
        param = failure.param.as_deref(),
        "request refused before generation"
    );
    failure
}

/// Refuse the request on `route` whose body did not parse.
pub fn refuse_body(state: &AppState, route: &str, rejection: JsonRejection) -> Failure {
    state.stats.fold_failure();
    // The status answered, which is not always the rejection's own.
    let failure = Failure::from(rejection);
    tracing::warn!(
        req = next_req_id(),
        route,
        status = openai_status(&failure.kind).as_u16(),
        "request refused before generation"
    );
    failure
}

/// Log the refusal of request `req` by its preparation, after its arrival line. `input` is the
/// route's prompt field.
pub fn log_unprepared(req: u64, input: &str, e: &anyhow::Error) {
    // A context length's text is built from the field's name and token counts alone.
    let (param, error) = match e.downcast_ref::<ContextLengthExceeded>() {
        Some(c) => (Some(input), Some(c.to_string())),
        None => {
            let logged = Logged::of(e);
            (logged.param, logged.error)
        }
    };
    let error = error.map(tracing::field::display);
    // A fault of the request's is a warning; one of the server's own is an error.
    if matches!(
        Failure::from_error(e, input, req).kind,
        FailureKind::Internal(_)
    ) {
        tracing::error!(req, param, error, "request refused before generation");
    } else {
        tracing::warn!(req, param, error, "request refused before generation");
    }
}
