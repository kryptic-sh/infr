//! `GET /v1/models` and `GET /v1/models/{id}`: the hosted models' cards.
//!
//! Both routes are gated by the API key. They name every model the process is serving, and an
//! unauthenticated caller of a keyed server must not be able to inventory what is hosted.

use axum::{
    Json,
    extract::{Path, State, rejection::PathRejection},
    http::HeaderMap,
    response::{IntoResponse, Response},
};

use crate::{
    AppState, Failure, ModelCard, ModelsResponse, auth_gate, manager::ReplicaGroup, openai_response,
};

fn card(state: &AppState, group: &ReplicaGroup) -> ModelCard {
    let models = state.manager.models();
    let context_length = group
        .replicas
        .iter()
        .filter_map(|&idx| {
            models[idx]
                .resident_engine()
                .and_then(|e| e.context_length())
        })
        .min();
    ModelCard {
        id: group.id.to_string(),
        object: "model",
        owned_by: "local",
        created: state.created,
        context_length,
    }
}

/// The hosted model list (deduplicated across replicas of the same model id).
pub async fn list_handler(State(state): State<AppState>, headers: HeaderMap) -> Response {
    if let Some(denied) = auth_gate(&state.cfg, &headers) {
        return openai_response(&denied);
    }
    Json(ModelsResponse {
        object: "list",
        data: state
            .manager
            .groups()
            .iter()
            .map(|g| card(&state, g))
            .collect(),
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
        return openai_response(&denied);
    }
    // A path that is not UTF-8 once decoded names no model either.
    let id = id.map_or_else(|_| String::new(), |Path(id)| id);
    match state.manager.group(&id) {
        Some(group) => Json(card(&state, group)).into_response(),
        None => openai_response(&Failure::model_not_found(&id)),
    }
}
