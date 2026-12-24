# An unknown model name is answered by the default model

2026-12-21.

Waiting on the owner.

`AppState::route` falls back to the default entry, and its doc says OpenAI
servers never answer 404 for a model name; OpenAI answers `model_not_found`.
Under `infr multi` a misspelt id gets another model's reply.

- **404 with the error envelope**, perhaps only when several models are served.
- **Keep the fallback** and document it.

Without a decision: correct that doc comment, and add `GET /v1/models/{id}`,
which today is a bare 404.

Recommendation (not an answer): 404 when several models are served; keep the
fallback for one, where clients often send a fixed name.
