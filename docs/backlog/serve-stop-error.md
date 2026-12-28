# `infr serve`: what a stop tells the requests it cuts short

2026-12-28. Found by reading; no server has been stopped to see it.

- **A real stop never answers `503`** (`overloaded_error` on the Messages
  routes), which the error table in [server.md](../server.md#errors) lists. It
  comes from `FailureKind::ShuttingDown`, which `prepare_bounded` and
  `acquire_slot` return only for a closed semaphore, and only tests close one.
- **A request stopped during a batched prefill fails** with "aborted: shutdown
  requested" (`seam/runner/prefill.rs`). `Failure::from_error` takes it for the
  server's own fault: a `500` `api_error`, or an `error` event when streamed.
  The message is only logged; the client is told of an internal error. Chat
  takes the same path.
- **A request stopped while decoding seems to end as if complete:** the decode
  loop breaks with the partial reply, and `finish_reason` (`serve/reply.rs`)
  reads that as `Stop`, `end_turn` on the Messages routes.

To close it: decide what a cut-short request is told in each case, type the
prefill's abort so that it can map to `ShuttingDown` (or drop `503` from the
table), and test both by setting the latch. The latch is process-wide and never
unsets (`infr_core::shutdown`), so such a test needs a process of its own.
