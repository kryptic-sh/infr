# The chat route adds a BOS only where the template writes one

2026-11-13.

Waiting on the owner.

For chat, `infr run` and `infr bench --workload text`, infr ignores
`tokenizer.ggml.add_bos_token`; llama.cpp prepends a BOS when the file sets it.
A model whose template leaves the BOS out and relies on the tokenizer would lose
it.

Read from the metadata of 21 cached GGUFs on 2026-12-24 (Qwen3, Qwen3-MoE,
Qwen3.5, Gemma 3, DiffusionGemma, LFM3, ERNIE 4.5, the Bonsai models): only
ERNIE-4.5-0.3B-PT sets the flag without `bos_token` in its template, and there
the publisher wants no BOS (`docs/server.md`, "Tokenization"). Llama 3.x,
SmolLM3, BitNet, DeepSeek and Gemma 4 files were not there to check.

Options:

1. Keep the template-only rule and document it.
2. Honour the flag. ERNIE 0.3B then answers as badly as in llama.cpp, unless its
   flag is overridden.

**No decision needed, `/v1/completions`:** without the key, `OaiRenderer` adds a
BOS only for `llama`. llama.cpp also does for the `llama-bpe` group, `tekken`,
`tekken-num3`, `nemotron-3.5-embed`, `chameleon` and `bert`, and for `gemma4`
even when the key says no. Take the default from the pre-type, as
`BPE_PRE_TYPES` does for `ignore_merges`.

**Not checked:** whether the Hugging Face tokenizer prefixes a space on ERNIE
4.5. Baidu's config has `add_prefix_space: false`; the GGUF lacks the key, so
infr and llama.cpp both add one.
