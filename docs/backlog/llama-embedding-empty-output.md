# `llama-embedding` can give a test no output

2027-01-02.

`gemma_embed_and_llama_embed_match_llama_embedding_when_installed`
(`crates/infr-llama/tests/synthetic_gemma_llama_embed.rs`) failed once in a full
local run under heavy load: on the `ge-llama-q8` case llama.cpp's
`llama-embedding` exited with success and printed nothing, so parsing its JSON
failed at "EOF while parsing a value". It passed alone right after. A later full
run the same day met it again, on `ge-llama-split`. The cause is unknown, and CI
has no `llama-embedding`, so it skips the comparison.

If it happens again: print the tool's stderr in the panic (it is dropped today
when the exit status is 0), which should name the cause. Three more test files
run the tool the same way (`runner_tests/embed.rs`,
`synthetic_modern_jina_bert.rs`, `synthetic_nomic_bert.rs`).
