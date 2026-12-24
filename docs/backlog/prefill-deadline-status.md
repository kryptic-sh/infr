# Which status answers a deadline that fires during prefill?

2026-10-27.

Waiting on the owner.

With `serve.request_timeout_secs` set, a deadline that fires before the first
token makes the generation fail with "request cancelled during prompt prefill".
`run_unary` answers 500, a stream gets an error frame. After output has started,
the same deadline is a 200 with `finish_reason: "length"`. Seen on the CPU with
Qwen3-0.6B (2026-10-27).

- **(a)** Keep the 500: nothing was produced.
- **(b)** Answer 504, or a `timeout` error type on a stream, so a client can
  tell a timeout from a crash and retry it differently.

The change is small: `run_unary` and `StreamJob` both know that the deadline
fired. No recommendation is on record.
