# Only the opt-in deep gate reaches the split-K flash prefill

2026-11-30, updated 2027-01-02.

**Kind:** coverage gap. The coopmat flash prefill splits the keys only from
`attn_flash.min_kv` (4096) keys (`AttnSplit::policy`,
`crates/infr-vulkan/src/tuning.rs`), and the gate's prompts are at most 185
tokens (`gate::PROMPTS`). So every run of the normal gate prefills at one split.
The partials and their `attn_flash_combine` merge over 2 to 8 splits are scored
on a model only by the `gpu_deep_tolerance_*` tests, which prefill at 16384 keys
(their `gpu` and `gpu-float` runs take the policy's split count) but are not in
the gate's filter; otherwise op tests hold them.

To do: give the normal gate a split-K flash case. A forced configuration that
pins `attn_flash.splits` (2 and 8) on the long prompt, scored against the same
rows, reaches the partial-and-combine path at the gate's lengths without a
4096-token prompt. Or decide that the deep tests are enough and delete this.
