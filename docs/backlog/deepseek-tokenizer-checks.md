# DeepSeek: chat-template end tokens and two tokenizer names, unchecked

2026-12-13.

- **Does a DeepSeek chat template end a turn on a token outside the stop set?**
  The set is the GGUF's `eos`, `eot` and `eom` ids and the `EOG_TOKEN_TEXTS`
  names the vocabulary types as control tokens (`eog_ids`,
  `infr-llama/src/eog.rs`); the DeepSeek end-of-sentence token is one of them.
  To settle it, compare `tokenizer.chat_template` and the eos and eot keys of a
  V2-Lite, a V3 and a V4 file with what `eog_ids` returns. The V2-Lite file
  comes with the item on DeepSeek test files.
- **`hunyuan-dense` and `hy_v4`** map to the DeepSeek V3 split list in
  `tokenizer.rs`, as in llama.cpp. No real file with either name was checked.
