# Streaming callbacks run while the slot holds the GPU

2026-11-08.

The decode loop in `seam/runner/decode.rs` takes `req.gate_pass()` once per
iteration and keeps it to the end, so `on_token` (detokenize,
`ChatStream::push`, the stop matcher, the SSE JSON, the send) runs inside it,
for a chain and for a single step. Every other slot of `--parallel N` waits on
that host work. Cost not measured.

Fix: drop the pass when the GPU calls return, before the callbacks. First check
that no callback touches the queue or a command pool. Measure with four slots:
total t/s and the time between tokens.
