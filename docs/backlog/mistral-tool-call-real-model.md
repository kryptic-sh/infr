# Run the Mistral tool-call round trip on a real model

2026-12-26.

**Tag:** chat · **Blocked on:** nothing (`mistral3` landed as `93c5b8ad3`)

`infr serve` reads Mistral's marked tool calls, tested on synthetic vocabularies
and templates only. `a_tool_call_round_trips_on_a_real_model`
(`infr-cli/src/cmd/serve/mistral_tests.rs`) has no recorded run: it is
`#[ignore]`d because it needs `unsloth/Ministral-3-3B-Instruct-2512-GGUF` Q4_K_M
in the Hugging Face cache.

Run it, and check by hand that the real tokenizer and template give a parsed
call for `auto` and `required`, and that the history with the call and its
result renders.
