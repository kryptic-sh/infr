# `embedded_tokenizer_matches_sidecar` passes without running

2026-11-11.

The test needs a `tokenizer.json` beside the Qwen3-0.6B GGUF. A Hugging Face
cache snapshot has none, so it prints a skip and passes, in CI too. Either
download the publisher's `tokenizer.json` in the `cpu-goldens` job and point the
test at it, or mark it `#[ignore = "needs …"]`.
