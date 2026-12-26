# An unknown model name is answered by the default model

2026-12-21.

Waiting on the owner.

A generation request naming an unknown model gets the default model's reply
(`AppState::route`); OpenAI answers `model_not_found`, as `GET /v1/models/{id}`
does here. Under `infr multi` a misspelt id gets another model's reply.

- **404 with the error envelope**, perhaps only when several models are served.
- **Keep the fallback** and document it.

Recommendation (not an answer): 404 when several models are served; keep the
fallback for one, where clients often send a fixed name.
