# `infr serve`: a stop mid-forward fails the reply on Vulkan

2026-12-28.

A stop of the server that arrives while a Vulkan forward is being recorded loses
the reply being generated: the client gets a `500`, or an error frame on a
stream, not what was decoded so far with `finish_reason: "length"`. The op loop
in `infr-vulkan/src/adapter/exec.rs` returns `Error::Aborted` once the latch is
set. For a dense or MoE model `run_step` passes it on with `?`; a replayed or
chained decode does not poll there. For diffusion-gemma `diffusion_generate`
passes on the errors of `session.prefill` and `session.denoise` the same way, so
the blocks already generated are lost too.

**To close:** where a decode loop, the diffusion block loop included, gets
`Error::Aborted` with tokens already generated, end the generation as a poll
between tokens does (marking the request with `abort_requested`) and keep what
it has. The KV record must then leave out the unfinished step.

**Evidence:** by reading only; never reproduced on a running server, and no
test.
