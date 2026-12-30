# Which dependencies to replace with our own crates, and in what order

2026-12-30.

**Waiting on the owner.** Proposed order when this was raised: tokenizer, the
allocator, `llguidance`, the Metal bindings. The allocator (`heapr`,
`docs/internals/vulkan-memory.md`) and tokenizer (`tknz`) are since done. Left
to decide: whether to replace `llguidance` and the Metal bindings at all, and in
which order.

Options: (a) `llguidance`, then the Metal bindings; (b) the Metal bindings, then
`llguidance`; (c) neither for now.

Recommendation (not an answer): the original proposal was the order in (a); no
reason for it is on record.
