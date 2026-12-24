# Chat templates: gaps against Python that could be closed

2026-11-13.

The known limits are in `docs/server.md`, "Chat templates"; each is pinned in
`KNOWN_GAPS`.

- **`~` on a float** is the only gap a checked template reaches (GigaChat3 and
  3.1, functionary v3.2): `1e-06` prints as `0.000001`. minijinja has no hook
  for `~`. Look again when porting to 3.x.
- **Filters `build_env` could add or wrap**, none reached by a cached template:
  `int` and `float` with a default for text that is no number, `round` with a
  method and Python's rounding, `replace` with a count, `center`, `wordcount`,
  `striptags` (minijinja-contrib has the last two).
- **The tool block follows the request, not llama-server.** llama-server
  rebuilds each tool as `{type, function: {name, description, parameters}}`,
  dropping other keys and filling an empty `description`. infr passes the
  request's `tools` on as they came, so another key order or an extra key gives
  another prompt. Read in the code, not rendered.
- A tool call's `arguments` string that is not JSON stays a string in infr;
  llama.cpp refuses it for templates that take an object.
- The expected strings in `generation.rs`'s tests were checked once against
  Jinja2 by hand. Moving them into the `jinja2_text.json` fixture would keep
  them checked.
