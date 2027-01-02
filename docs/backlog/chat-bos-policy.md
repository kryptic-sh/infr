# Warn when a file asks for a BOS that its chat template leaves out

2026-11-13, decided by the owner 2027-01-02.

For chat, `infr run` and `infr bench --workload text`, infr adds a BOS only
where the chat template writes one and ignores `tokenizer.ggml.add_bos_token`;
llama.cpp prepends one when the file sets the flag. A model that relies on the
flag would lose its BOS without a word.

**Decided:** keep following the template, document it, and print one warning at
load when the file sets the flag and its template writes no BOS. Embedding-only
models are left out: they honour the flag and use no template.

Of the chat files read so far only ERNIE-4.5-0.3B-PT disagrees, and there the
flag is wrong: its publisher wants no BOS (`docs/server.md`, "Tokenization").
Llama 3.2, Mistral Small 3.2, Gemma 4, BitNet and DeepSeek-R1-Distill-Llama set
the flag and write the BOS in the template (read 2027-01-02).

**Also open, `/v1/completions`:** without the key, `OaiRenderer` adds a BOS only
for `llama`. llama.cpp also does for the `llama-bpe` group, `tekken`,
`tekken-num3`, `nemotron-3.5-embed`, `chameleon` and `bert`, and for `gemma4`
even when the key says no. Take the default from the pre-type.

**Not checked:** whether the Hugging Face tokenizer prefixes a space on ERNIE
4.5. Baidu's config has `add_prefix_space: false`; the GGUF lacks the key, so
infr and llama.cpp both add one.
