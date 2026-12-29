# `infr serve`: what JSON mode, the Host check and prepare-once left

2026-11-21.

`response_format`, the `Host` check, SSE keep-alive, `serve.max_body_bytes` and
preparing a request before it takes a slot have shipped. Left, all read in code
unless marked. The decisions and what JSON mode does are in `docs/server.md`,
"Tool calls and constrained replies" and "Request fields" (`max_tokens: -1`):

- **Numbers in intersected subschemas keep only the schema's own bounds**
  (`allOf`, applicators beside sibling keywords, a property matching a pattern
  property, definitions referenced from those places): adding bounds or the
  any-value definition there makes llguidance refuse valid schemas. A digit run
  there can still reach `max_tokens`.
- **The stack measurements behind `MAX_COMPILE_LEVELS` are debug-build ones**;
  intersection-heavy chains were not re-measured in release, where frames are
  smaller. `the_keyword_lists_match_the_installed_llguidance` notices an
  llguidance upgrade that refuses or implements a listed keyword, not one that
  starts implementing a keyword infr treats as an annotation.
- **The `/v1/chat/completions` prompt is still tokenized twice**
  (`prepare_for_server`) — once to count it, once inside the backend, which
  takes text. `/v1/completions` was fixed via `prepare_completion_for_server`
  and `GenBackend::generate_ids` (`975847611`). Removing the remaining double
  tokenization needs a token-input path on every backend. The render and the
  grammar compile happen once.
- **MTP sessions report no context limit before generation**, so an over-long
  prompt there is still refused by the runner, as a typed error frame on a
  stream.
- **Not compiled or run here:** the macOS-only `supports_constraint` and
  `max_prompt_tokens` overrides in `chat/metal.rs`; JSON mode on Metal; the
  DiffusionGemma reply trim on a real model (its sizing is tested as a pure
  function).

Known issue:
[`llguidance`'s decimal arithmetic cannot enforce some number limits](../known-issues.md#llguidances-decimal-arithmetic-cannot-enforce-some-number-limits),
[`llguidance` refuses valid schemas with added bounds in intersections](../known-issues.md#llguidance-refuses-valid-schemas-with-added-bounds-in-intersections).
