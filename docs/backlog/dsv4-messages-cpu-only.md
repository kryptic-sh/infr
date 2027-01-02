# Messages and comments still say V4's compressed layers are CPU-only

2027-01-02.

Metal runs the compressed layers of `deepseek4`; only Vulkan refuses them. These
still say otherwise:

- The error of `refuse_dsv4_compressed_on_gpu`
  (`crates/infr-llama/src/seam/runner/refusals.rs`): "the compressed tiers run
  on the CPU backend only so far". Name Metal too, and check what the tests
  compare of the text.
- The docs of `refuse_dsv4_shapes` in the same file and of `batched_prefill_ok`
  (`crates/infr-llama/src/seam/dsv4_emit.rs`): both say that a GPU refuses these
  layers. The second gives it as a reason why only the CPU prefills V4 in
  chunks, so look at the reason again for Metal.
- The doc of `Config::deepseek4` (`crates/infr-llama/src/config.rs`): the
  compressed tiers are emitted "on the CPU backend only".

Another outdated comment, in `crates/infr-llama/src/seam/forced.rs` where the
Vulkan run calls `forced_run_bound` with `route_scores` off: "`moe_topk` writes
a selection, not the scores it ranked by". Since `b04709564` the shader has a
`-DWRITE_SCORES` build, which the recorder uses for `Op::MoeRoute::dst_scores`.
Either reword it or ask for the scores.
