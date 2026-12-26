//! A request a generation route refuses before generating: how it is counted, logged and
//! answered.
//!
//! A refusal for a field's fault is logged by the field's name, without any error text that can
//! quote the request.

use axum::{extract::rejection::JsonRejection, response::Response};

use crate::{
    AppState, ContextLengthExceeded, ParamError, body_rejection, param_error, stats::next_req_id,
};

/// Refuse the request on `route` for its field `param`. `model` is the request's `model`.
pub fn refuse(
    state: &AppState,
    route: &str,
    model: &str,
    param: &str,
    message: String,
) -> Response {
    state.stats.fold_failure();
    let model = state.route(model).id;
    tracing::warn!(
        req = next_req_id(),
        route,
        model = &*model,
        param,
        "request refused before generation"
    );
    param_error(Some(param), message)
}

/// Refuse the request on `route` whose body did not parse.
pub fn refuse_body(state: &AppState, route: &str, rejection: JsonRejection) -> Response {
    state.stats.fold_failure();
    // The status answered, which is not always the rejection's own.
    let response = body_rejection(rejection);
    tracing::warn!(
        req = next_req_id(),
        route,
        status = response.status().as_u16(),
        "request refused before generation"
    );
    response
}

/// Log the refusal of request `req` by its preparation, after its arrival line. `input` is the
/// route's prompt field.
pub fn log_unprepared(req: u64, input: &str, e: &anyhow::Error) {
    if let Some(p) = e.downcast_ref::<ParamError>() {
        // Its text can quote the request.
        tracing::warn!(req, param = p.param, "request refused before generation");
    } else if let Some(c) = e.downcast_ref::<ContextLengthExceeded>() {
        // Its constructors put only the field's name and token counts in the text.
        tracing::warn!(
            req,
            param = input,
            error = %c,
            "request refused before generation"
        );
    } else {
        // A failure of the server's own.
        tracing::warn!(
            req,
            error = %format_args!("{e:#}"),
            "request refused before generation"
        );
    }
}
