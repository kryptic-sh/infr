# North Mini Code's Cohere2MoE replies have no tool-call grammar

2027-01-01.

**Tag:** chat · grammar · tests

The parsing half is in: `OutputFormat::Cohere2MoE` reads North Code's markers
(`infr_chat::Marker`, U+FDDC to U+FDE1), its `<|START_TEXT|>` text and its
`<|START_ACTION|>` calls, so a free reply's calls come back as `tool_calls`
([server.md](../server.md#cohere2moe-format)).

What is left is the grammar half: a Cohere2MoE model refuses a forced
`tool_choice` (`400` naming `tool_choice`) and every `response_format` reply
(`400` naming `response_format`), because `ToolConstrainer` builds no grammar
for the format (`no_cohere_grammar` in `grammar/request.rs`).

To finish, following llama.cpp's `common/parsers/cohere2moe.cpp` and
`standard_json_tools` in `common/chat-peg-parser.cpp`:

- a forced call: `<|START_ACTION|>`, then the array of
  `{"tool_call_id": …, "tool_name": NAME, "parameters": {…}}` objects, then
  `<|END_ACTION|>` — `tool_choice: "required"` allowing one call or several as
  `parallel_tool_calls` says, the id a string or a number;
- `response_format` with callable tools: the JSON answer inside
  `<|START_TEXT|>`…`<|END_TEXT|>`, or the calls between the action markers. What
  ends a text reply (`<|END_TEXT|>`, `<|END_OF_TURN_TOKEN|>`) is not in
  `EOG_TOKEN_TEXTS`, so admitting one needs deciding first; that is why the
  whole `response_format` arm is refused for now;
- tests over each grammar's accepted token sequences, as
  `grammar/mistral_tests.rs` does for Mistral's, and the serve tests' refusal
  case (`a_constrained_reply_is_refused_for_having_no_grammar`) goes with the
  refusal.

Reported via kryptic-sh/hrdr#66 by @roehnan:
`unsloth/North-Mini-Code-1.0-GGUF:UD-Q4_K_M` served by infr returned its tool
calls as plain text. The full analysis, the llama.cpp reference
(`common/parsers/cohere2moe.cpp`, detected in `common/chat.cpp` as Cohere2 MoE /
North Code) are in
[kryptic-sh/infr#239](https://github.com/kryptic-sh/infr/issues/239).
