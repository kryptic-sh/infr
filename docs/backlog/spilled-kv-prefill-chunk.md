# Which prefill chunk a session with a spilled KV cache should use

2026-11-25.

A session whose KV cache is partly in system RAM prefills at the shortest chunk
unless `INFR_UBATCH` pins one (`spill_ubatch`; `docs/config.md`, `[kv]`). The
owner's instruction (2026-11-25): measure, change the default where the result
is clear, and bring a real trade-off back.

Measure prefill and decode with a short and a tall chunk on a spilled session,
on the RX 7900 XTX under `INFR_MAX_VRAM`, in a quiet window.
[`kv-spill-left`](kv-spill-left.md) has the related question, spilling the cache
against streaming the weights; it covers decode only.
