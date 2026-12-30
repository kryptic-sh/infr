# Chat templates: remaining divergences from llama-server

2026-12-30.

The template engine moved from `minijinja` to `jnjr`, closing all Python text,
operator, tuple/range, and formatting gaps previously pinned in `KNOWN_GAPS`
(only the two deliberate resource limits remain in
`crates/infr-chat/tests/jinja2_text.rs`). What stays open is request-shaping
behaviour outside the engine:

- **The tool block follows the request, not llama-server.** llama-server
  rebuilds each tool as `{type, function: {name, description, parameters}}`,
  dropping other keys and filling an empty `description`. infr passes the
  request's `tools` on as they came, so another key order or an extra key gives
  another prompt. Read in the code, not rendered.
- A tool call's `arguments` string that is not JSON stays a string in infr;
  llama.cpp refuses it for templates that take an object.
