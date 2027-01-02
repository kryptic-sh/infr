# A deadline that fires during prefill answers 504

2026-10-27, decided by the owner 2027-01-02.

With `serve.request_timeout_secs` set, a deadline that fires before the first
token makes the generation fail with "request cancelled during prompt prefill".
`run_unary` answers 500, a stream gets an error frame. After output has started,
the same deadline is a 200 with `finish_reason: "length"`. Seen on the CPU with
Qwen3-0.6B (2026-10-27).

**Decided:** answer 504, and a `timeout` error type on a stream, so that a
client can tell a timeout from a crash and retry it differently.

The change is small: `run_unary` and `StreamJob` both know that the deadline
fired. `docs/server.md` changes with it.
