# 59 — The OpenAI and Anthropic APIs in `infr serve`

**Status:** approved by the owner 2026-12-26, decisions D1 to D4 included. The
audit was made the same day against `8ba824481` and is folded in below. Slices 1
to 16 are done (Codex's recorded requests as test fixtures are open).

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
  refused by name. `store` is accepted and answered with `false`, since clients
  send it by default.
- **D2: an image from an Anthropic client becomes a note** that the model cannot
  see it. The client resends the whole conversation each turn, so an error would
  block every later turn. The OpenAI routes keep their `400`.
- **D3: `infr launch <claude|codex|hrdr|opencode> <model>`** starts the server
  and opens Claude Code, Codex, hrdr, or opencode already set up for it (done).
- **D4: it runs beside the model work**, since it touches other files.
  Embeddings come last.

## What the audit found

**Facts the design rests on** (Claude Code's gateway docs, and `openai/codex` at
`f8cc658`, read 2026-12-26):

- **Headers and data must start within five minutes**, for both clients. Today a
  request that waits for a slot gets nothing until it has one, so the new routes
  open their stream first. Claude Code accepts `ping` events; Codex needs a
  parsed event, so `response.in_progress` is repeated.
- **Codex drops plain reasoning text on replay** and returns only
  `encrypted_content`, so the reasoning travels in there: encoded, not secret,
  treated as client text, bounded in size.
- **Codex may offer a hosted `web_search` tool by default**, and gives an
  unknown model no freeform `apply_patch`.
- **System text in the middle of a conversation is folded** into the last tool
  result or the neighbouring user message, the same way each time. As a new user
  message inside a tool loop it makes Qwen's templates drop earlier reasoning,
  and the prompt cache is lost on every step.
- **Claude Code's attribution block is dropped:** it differs between
  conversations and stands first in the prompt.
- **A side request takes the only slot** and evicts the main conversation, so
  D3's launcher starts with two slots or more and passes on the context per
  slot.
- llama.cpp's converter is not a model for: a named `tool_choice`, `is_error` on
  a tool result, results placed before text, reasoning that comes after text,
  and `sequence_number`.

**What the engine lacks:** the counts behind an over-long prompt.

## Slices

New code goes in its own modules (`anthropic/`, `responses/`). 1 to 5 run in
order; 6 and 7 can overlap 4 and 5; Responses needs 5 to 7 only.

1. **Tests first (done):** golden replies of today's routes, and one table over
   every route for the key, host, body-limit and error-shape checks.
2. **Gaps that need no engine work (done)**, and `GET /v1/models/{id}`. The
   model card gets `context_length`, the tokens one request really gets, and a
   refused field answers "unsupported parameter" with its name: hrdr reads both.
3. **Moves only (done):** split `request.rs` and `runner.rs`.
4. **One failure type (done),** built by the auth, host and body layers too and
   worded for OpenAI in one place. Anthropic's wording, and the choice between
   them by path, come with slice 8.
5. **One admission path (done)** (prepare, count, limits, log, metrics) for
   every route.
6. **Engine (done):** the matched stop string, context full, reasoning tokens,
   the first-token signal.
7. **Engine (done):** thinking and effort per request, one call at most; the
   chat fields that use them.
8. **Messages, not streamed,** `count_tokens`, and sign-in by `x-api-key`
   **(done)**.
9. **Messages streamed,** with early headers and pings **(done)**.
10. **Claude Code:** attribution, `document` and `search_result` blocks and
    folding later system messages, with reasoning a model cannot follow left
    out, deferred tools and tool references, and prefix-reuse tests **(done)**;
    the guide is begun, and `scripts/claude-code-check.py` checks a real client;
    recorded requests as test fixtures are open.
11. **`infr launch <claude|codex|hrdr|opencode> <model>`** (D3) **(done)**:
    starts the server on a loopback port (ephemeral unless `--port`), two slots
    by default (`--slots`), configures `claude`, `codex`, `hrdr`, or `opencode`
    with the server's endpoint, key, model and slot context, and stops the
    server and exits with the child's status (`codex` added alongside slice 13).
12. **Responses, not streamed,** and both `input_tokens` routes **(done)**.
13. **Responses streamed,** and the guide **(done)**; Codex's recorded requests
    as test fixtures are open.
14. **Custom tools with grammars (done):** `type: "custom"` (`text` and
    `grammar` with `lark` or `regex`),
    `tool_choice: {"type": "custom", "name": ...}`, `custom_tool_call` /
    `custom_tool_call_output` history replay, and plain + streamed
    `custom_tool_call` output items (`response.custom_tool_call_input.delta` /
    `.done`).
15. **Cache reuse (done):** fixed leading-whitespace emission before
    `<tool_call>` blocks in `ChatStream` (so turn N+1's chat-template replay
    matches turn N's token prefix across tool-call loops), verified JSON
    argument key-order/spacing preservation across all three APIs, and added
    session-affinity slot preference in `infr-llama` (`pick_continuation`
    tie-breaking and `pick_recycle` warm-slot protection via `prompt_cache_key`,
    `metadata.user_id`, and `x-session-id` / `session_id` headers).
16. **Embeddings (done):** `<arch>.pooling_type` (`none`, `mean`, `cls`, `last`,
    `rank`, defaulting to `last`), post-`output_norm` pooling in `infr-llama`
    without evaluating the LM head, L2 normalization, Matryoshka `dimensions`
    truncation, and `POST /v1/embeddings` in `infr-server` and `infr-cli`.

## Open questions

Waiting on the owner; each goes ahead with the recommendation until answered.

- **Q1: text sent beside tool results.** Append it to the last tool message
  (recommended: keeps the prompt cache on Qwen), or send it as a user message,
  as the client wrote it.
- **Q2: hosted tools on Responses.** Drop them with a warning unless
  `tool_choice` forces one (recommended: Codex may always send one), or refuse.
- **Q3: an unknown model name on the new routes.** Fall back to the default
  model as today (recommended: background requests name a `claude-*` model), or
  answer `404`.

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
- The existing routes answer byte for byte as slice 1 recorded them, the fixes
  of slices 2 and 7 aside.
