# Pin the chat-template clock for the gate's chat prompt and gemma-4-E2B

2026-11-19.

`infr-chat` now accepts a caller-supplied clock (`render_template_at`,
`render_chat_jinja_at`, `render_chat_user_at`) and `SeamModel::render_chat_at`
pins `cpu_act_quant`'s prompts to a fixed timestamp. What remains from the
2026-11-19 golden audit (`docs/internals/cpu-activations.md`): check whether
`unsloth/gemma-4-E2B-it-GGUF`'s embedded `tokenizer.chat_template` calls
`strftime_now` and, if it does, pin its CPU golden prompt to a fixed clock.

`chat_prompt` (`crates/infr-llama/src/tolerance/greedy.rs`) also renders with
today's date, so the Llama-3.2-1B row's greedy chat prompt changes daily. The
fix is to render it through `render_chat_at` with a fixed instant.
