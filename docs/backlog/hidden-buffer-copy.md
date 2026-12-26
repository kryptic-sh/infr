# Every fused residual add copies its result back into `hidden`

2026-12-26.

**Tag:** vulkan · speed · memory

A prefill `Linear` fused with its residual `Add` cannot write `hidden` in place:
it reads `hidden` as the residual, and the tile also writes whole 64-row tiles.
So `with_padded_dst` records into a padded buffer and copies the rows back,
twice per layer. On Qwen3-8B at 1,024 rows that is 72 copies of 16 MiB, 1.1 GiB
per forward.

**Idea:** let the graph alternate between two row-padded hidden buffers, so that
each fused add reads one and writes the other. That removes the copies and the
padded buffer for the price of one more hidden buffer.

**First:** measure what the copies cost, with `INFR_PROF_OPS=1` or by timing one
copy of that size, since nothing here says yet that they matter.
