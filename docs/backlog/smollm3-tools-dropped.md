# SmolLM3's tool definitions are dropped silently

2026-11-13, decided by the owner 2027-01-02.

The chat template in the SmolLM3 GGUFs of `unsloth`, `ggml-org` and
`lmstudio-community` reads `xml_tools` and `python_tools`, never `tools`, which
is what `render_template` passes. A request with tools renders like one without,
and nothing errors. llama.cpp passes `tools` only, too.

The fault is the template's: its publisher made it read `tools` on 2025-07-09
(`HuggingFaceTB/SmolLM3-3B`, commit `486a602f6`), a day after those files were
made. `bartowski`'s GGUF has the fix.

**Decided:** pass the request's tools as `xml_tools` too where a template names
`xml_tools` but never reads `tools`. Also needed:

- replayed `tool_calls`, which neither version of the template has a branch for;
- a check that replies parse (they look like Hermes calls);
- a test that the old template then renders the tool block that the fixed one
  renders, and that a template reading `tools` is left alone.
