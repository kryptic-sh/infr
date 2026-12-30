# Verify the MTP head's in-place q+gate read on Metal

2026-12-30.

`emit_attention` (`crates/infr-llama/src/mtp/graph.rs`) now reads `qg` in place
via `x_stride` on `Op::QkNormRope` and `gate_stride` / `gate_block_width` on
`Op::GatedAct`, verified bit-for-bit against the prior `Op::CopyStrided` split
on CPU and Vulkan
(`mtp_head_inplace_qg_logits_match_split_reference_cpu_and_vulkan`).

Remaining: verify on macOS/Metal. `crates/infr-metal` implements both strided
paths (`rope_ffn.metal`, `exec/norm_rope.rs`, `exec/arithmetic.rs`) for the
trunk's `c.attn_out_gate` branch, but
`crates/infr-metal/tests/parity/norm_rope.rs` and `gated.rs` only cover
`x_stride = 0` and `gate_stride = 0` / `gate_block_width = 0`, and the MTP head
has not yet been run on Metal.
