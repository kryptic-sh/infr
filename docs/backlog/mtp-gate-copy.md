# The MTP head copies the q+gate output apart

2026-12-24.

`emit_attention` (`crates/infr-llama/src/mtp/graph.rs`) splits `qg` into `q` and
`gate_a` with one `Op::CopyStrided` per head and half, and `QkNormRope` and
`GatedAct` read the copies. The trunk's `emit_attention`
(`seam/runner/attention.rs`) reads `qg` in place (`x_stride`, `gate_stride`,
`gate_block_width`). Doing the same in the head is a possible small speed gain
for drafting, unmeasured. Read in the code, not timed. It needs the head's
logits compared on each backend.
