# Replies cut inside a character

2026-12-07.

Waiting on the owner.

A non-streamed reply returns a held incomplete UTF-8 tail as U+FFFD
(`finish_stream`).

1. **SPM vocabularies give one U+FFFD per byte**, llama.cpp one per sequence.
   Accept it, or carry the raw bytes to the flush.
2. **`infr run` drops the cut character**, since it has no `RequestCtx`. Leave
   it, or flush at the end of a turn.

Recommendation (not an answer): accept 1, flush in 2, so the CLI does not lose
output silently.

Untested, read only: the flush on the Metal speculative path and on the parallel
Vulkan server.
