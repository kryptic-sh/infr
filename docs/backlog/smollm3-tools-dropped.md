# SmolLM3's tool definitions are dropped silently

2026-11-13.

Waiting on the owner.

SmolLM3's template reads `xml_tools` and `python_tools`, never `tools`, which is
what `render_template` passes. A request with tools renders like one without,
and nothing errors. llama.cpp does the same.

Options:

1. Refuse tools for a template that names `xml_tools` but not `tools`: an honest
   error, and a departure from llama.cpp.
2. Map `tools` to `xml_tools`. The tool text already prints as Python's
   (`string` filter). Also needed: replayed `tool_calls`, which the template has
   no branch for, and a check that replies parse (they look like Hermes calls),
   with a test against a Hugging Face render.
3. Leave it as llama.cpp has it, and document it.
