//! `GET /v1/models` and `GET /v1/models/{id}`: the hosted models' cards.
//!
//! Both routes are gated by the API key. They name every model the process is serving, and an
//! unauthenticated caller of a keyed server must not be able to inventory what is hosted.

use axum::{
    Json,
    extract::{Path, State, rejection::PathRejection},
    http::{HeaderMap, StatusCode},
    response::{IntoResponse, Response},
};

use crate::{AppState, ModelCard, ModelsResponse, auth_gate, invalid_request, state::ModelEntry};

fn card(state: &AppState, entry: &ModelEntry) -> ModelCard {
    ModelCard {
        id: entry.id.to_string(),
        object: "model",
        owned_by: "local",
        created: state.created,
        context_length: entry.engine.as_ref().and_then(|e| e.context_length()),
    }
}

/// The hosted model list.
pub async fn list_handler(State(state): State<AppState>, headers: HeaderMap) -> Response {
    if let Some(denied) = auth_gate(&state.cfg, &headers) {
        return denied;
    }
    Json(ModelsResponse {
        object: "list",
        data: state.models.iter().map(|m| card(&state, m)).collect(),
    })
    .into_response()
}

/// One model's card, by its exact id. The id takes the rest of the path, as an `org/repo:quant`
/// id holds slashes. Unlike a generation request, an unknown name is a `404`.
pub async fn model_handler(
    State(state): State<AppState>,
    headers: HeaderMap,
    id: Result<Path<String>, PathRejection>,
) -> Response {
    if let Some(denied) = auth_gate(&state.cfg, &headers) {
        return denied;
    }
    // A path that is not UTF-8 once decoded names no model either.
    let id = id.map_or_else(|_| String::new(), |Path(id)| id);
    match state.models.iter().find(|m| *m.id == *id) {
        Some(entry) => Json(card(&state, entry)).into_response(),
        None => invalid_request(
            StatusCode::NOT_FOUND,
            Some("model"),
            Some("model_not_found"),
            format!("The model `{id}` does not exist"),
        ),
    }
}
