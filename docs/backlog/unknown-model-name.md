# An unknown model name is answered by the default model

2026-12-21, decided by the owner 2027-01-02.

A generation request naming an unknown model gets the default model's reply
(`AppState::route`); OpenAI answers `model_not_found`, as `GET /v1/models/{id}`
does here. Under `infr multi` a misspelt id gets another model's reply.

**Decided:** 404 with the error envelope when several models are served. With
one model the fallback stays, since clients often send a fixed name.

To do: all generation routes alike, a test for each of the two cases, and
`docs/server.md`.
