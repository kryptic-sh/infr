# `infr serve`: finish reasons and panic recovery

2026-11-09.

- **Panic recovery resets the session only** (`lock_recovered`). Whatever the
  panic broke inside a backend stays broken, and requests that reach it fail.
- **`DiffusionGemmaChat::reset_kv` has no test** (it needs a real file).
