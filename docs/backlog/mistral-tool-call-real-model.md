# Run the Mistral tool-call round trip on a real model

2026-12-26.

**Tag:** chat · **Blocked on:** the `mistral3` architecture
([Plan 52](../plan/52-hot-model-families.md))

`infr serve` reads Mistral's marked tool calls, tested on synthetic vocabularies
and templates only. `a_tool_call_round_trips_on_a_real_model`
(`infr-cli/src/cmd/serve/mistral_tests.rs`) has never run: it is `#[ignore]`d
until `mistral3` loads Ministral 3 3B Instruct
(`unsloth/Ministral-3-3B-Instruct-2512-GGUF`, Q4_K_M).

When it loads: drop the `#[ignore]`, run the test, and check by hand that the
real tokenizer and template give a parsed call for `auto` and `required`, and
that the history with the call and its result renders.
