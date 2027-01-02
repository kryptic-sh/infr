# Chat templates: remaining divergences from llama-server

2026-12-30.

The template engine moved from `minijinja` to `jnjr`, closing all Python text,
operator, tuple/range, and formatting gaps previously pinned in `KNOWN_GAPS`
(only the two deliberate resource limits remain in
`crates/infr-chat/tests/jinja2_text.rs`). What stays open is request-shaping
behaviour outside the engine:

- A replayed tool call's JSON `arguments` are parsed for every template.
  llama.cpp parses them only for a template that takes an object
  (`func_args_not_string`, behind `supports_object_arguments`), so a template
  that prints them as text gets the request's own string there and a
  re-serialised value here. Read in the code, not rendered.
