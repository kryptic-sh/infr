# `infr serve`: a completion's prompt is tokenized twice

2026-12-26.

- **A completion's prompt is tokenized twice**: by `count_completion_tokens` to
  count it, then by the backend, which takes text.
