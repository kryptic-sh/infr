# Which dependencies to replace with our own crates, and in what order

2026-12-09.

**Waiting on the owner.** Proposed order when this was raised: tokenizer, the
allocator, `llguidance`, the Metal bindings. The allocator is since done
(`heapr`, `docs/internals/vulkan-memory.md`). Left to decide: whether to replace
the other three at all, and in which order.

Options: (a) tokenizer, then `llguidance`, then the Metal bindings; (b) another
order; (c) none of them for now.

Recommendation (not an answer): the original proposal was the order in (a); no
reason for it is on record.
