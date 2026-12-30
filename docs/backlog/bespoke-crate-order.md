# Which dependencies to replace with our own crates, and in what order

2026-12-30.

**Waiting on the owner.** Proposed order when this was raised: tokenizer, the
allocator, `llguidance`, the Metal bindings. The allocator (`heapr`,
`docs/internals/vulkan-memory.md`), tokenizer (`tknz`), and Jinja2 template
engine (`jnjr`) are since done, and the Metal bindings migrated off legacy
`metal`/`objc` onto minimal-feature `objc2` + `objc2-metal` + `objc2-foundation`
(matching `kryptic-sh/crcbl`'s `crcbl-mtl` pattern, so bespoke Metal bindings
are no longer needed). Left to decide: whether to replace `llguidance` at all.

Options: (a) replace `llguidance`; (b) keep `llguidance` for now.

Recommendation (not an answer): keep `llguidance` until a concrete limitation
justifies maintaining a bespoke grammar engine.
