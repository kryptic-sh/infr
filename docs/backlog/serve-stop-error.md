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
- **So does one stopped during a Vulkan prefill chunk:** `be.execute` returns
  `Error::Aborted`, which `prefill.rs` turns into plain text (`anyhow!("{e}")`),
  so its type is gone before the server sees it.

To close it: decide what a request stopped in its prefill is told. Either give
both aborts, the bail between chunks and the chunk's own, a type that
`Failure::from_error` maps to `ShuttingDown`, which makes the `503` real, or
drop that row from the table. A test sets the shutdown latch in a process of its
own (`infr_testkit::own_process`).
