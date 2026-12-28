# Stop a `response_format` reply at its first call

2026-12-28

A free reply with `parallel_tool_calls: false` stops at its first call. A
`response_format` reply that takes the tool-call branch does not: the grammar
(`infr-llama`'s `grammar/request.rs`) admits one or more `<tool_call>` blocks
whatever the request says, so later calls are generated, dropped by
`ConstrainedReply` and counted in `usage`
(`a_json_reply_without_parallel_calls_gets_one_call` pins the count).

Limiting the grammar to one call when the request asks for one would end such a
reply without an abort. It needs the limit passed to where the grammar is built
(`serve/prepare.rs`), and the same for each output format's call branch that
admits several.
