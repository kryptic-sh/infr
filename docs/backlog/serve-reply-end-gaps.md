# `infr serve`: finish reasons and panic recovery

2026-11-09.

- **Speculative decoding never reports how a reply ended.** `mtp/spec.rs` (MTP,
  parked) and `seam/model/spec.rs` (the Metal draft model) return `ctx_full` and
  `natural_stop` as `false`, so a reply cut by a full context says `stop`, and
  an end token on the last allowed position says `length`.
- **Panic recovery resets the session only** (`lock_recovered`). Whatever the
  panic broke inside a backend stays broken, and requests that reach it fail.
- **`DiffusionGemmaChat::reset_kv` has no test** (it needs a real file).
- **The hang-up tests allow 2 s** on real sockets (`infr-server`); a loaded
  runner could fail them.
- **Two tests in `infr-cpu/src/pool.rs` replace the process-wide panic hook,**
  which can hide another test's panic. Drop the hook, as the server tests do.
