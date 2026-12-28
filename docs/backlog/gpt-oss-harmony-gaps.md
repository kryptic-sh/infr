# Harmony: what constrained and replayed replies leave out

2026-12-28.

gpt-oss's replies and history work ([server.md](../server.md#harmony-format)).
Left open:

- **No reasoning before a forced call or a `response_format` reply.** infr
  primes past the `analysis` channel, as it renders other formats with thinking
  off. gpt-oss cannot switch reasoning off, and llama.cpp lets it reason first
  (`common_chat_params_init_gpt_oss`: `analysis` messages, then the constrained
  one), so answer quality may differ; not measured. It would take `analysis`
  messages at the start of `HarmonyCalls`' grammars and of the answer's, and the
  token budget then covers them.
- **LLM-jp 4.1's dialect is read as no format.** Its template carries
  `chat_format=llm-jp-harmony-v1`, writes a space after each marker and renders
  every call of a message as a group. llama.cpp reads it with
  `common_chat_params_init_llm_jp_harmony`; infr leaves it out of
  `template_is_harmony`, so its replies are `OutputFormat::Tagged`: the markers
  are removed and the header words stay in the text. No model of it was run. It
  would take a variant of `HarmonyStream`, the call grammars and the history
  step, checked against that handler.
