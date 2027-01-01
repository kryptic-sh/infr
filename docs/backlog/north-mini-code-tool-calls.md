# North Mini Code's Cohere2MoE tool calls come back as text (kryptic-sh/infr#239)

2027-01-01.

**Tag:** chat · tokenizer · tests

Reported via kryptic-sh/hrdr#66 by @roehnan:
`unsloth/North-Mini-Code-1.0-GGUF:UD-Q4_K_M` served by infr returns its tool
calls as plain text (reasoning text followed by a JSON array of
`{"tool_call_id", "tool_name", "parameters"}`), so clients see no `tool_calls`.
infr has no Cohere2MoE/North output format: `OutputFormat` only knows `Tagged`,
`Mistral` and `Harmony`, and the stream drops the
`<|START_ACTION|>`/`<|END_ACTION|>` control tokens, leaving the array as text.

The full analysis, the llama.cpp reference (`common/parsers/cohere2moe.cpp`,
detected in `common/chat.cpp` as Cohere2 MoE / North Code) and a fix sketch are
in the issue:
[kryptic-sh/infr#239](https://github.com/kryptic-sh/infr/issues/239).
