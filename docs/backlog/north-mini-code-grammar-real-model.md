# Run the Cohere2MoE grammars on a real North model

2027-01-01.

**Tag:** chat · grammar · tests

`infr serve` constrains a Cohere2MoE (North Code) request's forced `tool_choice`
and `response_format` reply with grammars built from the request's tool schemas
(`CohereCalls` in `crates/infr-llama/src/grammar/cohere.rs`), tested on
synthetic vocabularies and templates only
(`crates/infr-llama/src/grammar/cohere_tests.rs`,
`crates/infr-cli/src/cmd/serve/cohere_tests.rs`). No Cohere2MoE grammar, forced
`tool_choice` or `response_format` path has ever run against a real North GGUF
and tokenizer (`unsloth/North-Mini-Code-1.0-GGUF:UD-Q4_K_M`, #239).

Check by hand, once that model loads:

- a forced `tool_choice` yields a parseable action block, and
  `tool_choice: "required"` with `parallel_tool_calls` on writes several calls
  that all come back;
- a `response_format` reply with callable tools yields either parseable JSON in
  `<|START_TEXT|>`…`<|END_TEXT|>` or a parseable call, and without tools bare
  JSON;
- the file's `eos_token_id` / `eot_token_id` / `eom_token_id` really end a free
  reply at `<|END_OF_TURN_TOKEN|>`, as the EOG decision
  ([server.md](../server.md#cohere2moe-format)) assumes;
- the hazard that decision carries: if `<|END_TEXT|>` were that file's eos, eot
  or eom, the mandatory `<|END_TEXT|>` terminal of the text branch could never
  be written and the grammar would stick (a `500`). Read the three ids out of
  the file with `gguf-dump` before serving a release.
