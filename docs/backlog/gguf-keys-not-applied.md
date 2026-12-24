# GGUF keys infr reads past

2026-11-12.

- **`general.sampling.*` beyond `temp`, `top_k` and `top_p`.** llama.cpp also
  applies `min_p`, the penalties, `xtc_*`, `mirostat*` and `sequence`, and keeps
  its built-in `min_p` under a file's temperature. infr has no engine-wide
  setting for these (`min_p` and the penalties are per request), so a file that
  pairs a hot temperature with `min_p` loses the counterweight. It warns once
  (`SamplingHeader::unapplied`). Closing it means `sampling.*` keys for min-p
  and the penalties, then `SamplingHeader::declared` filling them. No file we
  have declares the missing keys.
- **`{arch}.embedding_length_out`** (16384 on DeepSeek V4: the hyper-connection
  streams before they are collapsed). llama.cpp sizes its embeddings output with
  it, never the logits. It matters only once infr has an embeddings endpoint.
