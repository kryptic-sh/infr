# 59 — The OpenAI and Anthropic APIs in `infr serve`

**Status:** approved by the owner 2026-12-26, decisions D1 to D4 included. The
audit (S1) has started; no code yet.

## Goal

Claude Code, Codex and any OpenAI or Anthropic client work against `infr serve`,
and the docs say which endpoint suits which use.

`main` serves `/v1/chat/completions`, `/v1/completions` and `/v1/models`, beside
`/health`, `/metrics` and `/status`. It has no Anthropic endpoint and no
Responses API, which OpenAI recommends for new projects.

## Endpoints to add

- **Anthropic:** `POST /v1/messages`, plain and streamed, and
  `POST /v1/messages/count_tokens`.
- **OpenAI:** `POST /v1/responses` with `/v1/responses/input_tokens`,
  `POST /v1/chat/completions/input_tokens` (llama.cpp's server has it), and
  `POST /v1/embeddings`.
- **Both:** `GET /v1/models/{id}`, and a model list that carries the fields each
  API expects, the context size among them.

**Not included:** hosted services (batches, files, vector stores, fine-tuning,
agents, moderation, web search) and OpenAI's Assistants API, which was shut down
in August 2026. Images and audio wait for models that take them
([plan 29](29-image-input.md)).

## Decisions (owner, 2026-12-26)

- **D1: stateless at first.** `previous_response_id` and `conversation` are
  refused by name. S5 checks that Codex does not need them.
- **D2: an image from an Anthropic client becomes a note** that the model cannot
  see it. The client resends the whole conversation each turn, so an error would
  block every later turn. The OpenAI routes keep their `400`.
- **D3: `infr claude <model>`** starts the server and opens Claude Code already
  set up for it. It is the last part of S4.
- **D4: it runs beside the model work**, since it touches other files.
  Embeddings come last.

## Slices

- **S1: audit the routes there are** against both specs, field by field: request
  and reply fields, streaming, errors, sign-in. Then fix the gaps, such as
  `reasoning_effort`, `parallel_tool_calls` and custom tools. A field infr
  cannot honour is refused by name or documented as ignored.
- **S2: split the shared part out of the chat handler**, with no change in
  behaviour, so that every API uses the same preparation, queueing, deadlines,
  cancellation, limits, metrics and logging.
- **S3: Anthropic Messages.** System blocks, tool calls and results, thinking,
  stop sequences, cached-token counts, sign-in by `x-api-key`, Anthropic's error
  format, and `ping` events while a long prompt is processed.
- **S4: Claude Code.** What it sends beyond the plain API: system messages in
  the middle of a conversation, its attribution block, tool search, and an
  over-long prompt answered in the wording that makes it compact. Then D3.
- **S5: Responses.** The typed event stream, function and custom tools,
  reasoning items for stateless replay, JSON output. Then Codex.
- **S6: embeddings.** Pooling in the model code, Qwen3-Embedding first, compared
  with llama.cpp's vectors on the same input.

## Docs, with each slice

`docs/server.md` gets a "Which endpoint?" section and a setup guide each for
Claude Code, Codex and opencode; `README.md` and the website follow.

- **Messages:** Claude Code, and apps built on the Anthropic SDK.
- **Responses:** Codex, and new OpenAI apps with tools or reasoning.
- **Chat Completions:** most other tools (hrdr, opencode, frameworks), and
  infr's extra sampling fields.
- **Completions:** raw text and fill-in-the-middle.
- **Embeddings:** search.

The Claude Code guide says that Anthropic does not support running it on other
models, and that `CLAUDE_CODE_MAX_CONTEXT_TOKENS` must be set to the context per
slot, since Claude Code assumes 1M tokens for a model it does not know.

## Acceptance

- Requests recorded from Claude Code, Codex and both official SDKs, with private
  data removed, are test fixtures.
- Claude Code and Codex each read, edit and test a small project over many turns
  on a real model. `usage` shows the prompt cache reused from turn to turn.
- The existing routes answer byte for byte as before S2, S1's fixes aside.
