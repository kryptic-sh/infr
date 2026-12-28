# What the CPU reference still reads from infr-vulkan

2026-12-07.

**Kind:** gap in the reference cache's fingerprint, found by grepping
`infr_vulkan::` in `crates/infr-llama/src` after moving the dtype tables.

The reference cache's code fingerprint (`crates/infr-llama/build.rs`) does not
hash `infr-vulkan`. The 2026-12-07 review found the CPU reference deciding from
its dtype tables; those now live in `infr-core`, `embed_gather_host_parity` in
`infr-cpu` holds the two embed paths bit-identical, and the "not hashed" claims
are corrected. A grep of the non-test `infr_vulkan::` uses in
`crates/infr-llama/src` found two reads left, neither verified to matter; the
uses inside the Vulkan and Metal sessions, which the CPU reference does not run,
were not traced further:

- `infr_vulkan::Recorder::SAMPLE_KMAX` in the `gpu_sample` gate
  (`seam/runner.rs`): the CPU backend reports `gpu_sample`, so a sampled
  reference (temperature above 0, `top_k` in range) takes `Op::Sample` or the
  host sampler by that constant. The tolerance gate's references are greedy or
  forced, so it is not reached today (read from the code, not run). Fix: move
  the constant to `infr-core` and test that `Op::Sample` on the CPU backend
  matches the host sampler.
- `infr_vulkan::decode_logits_direct_for` and `mapped_device_local` in
  `seam/logits.rs` `write_direct`: chooses a copy path for the logits row, not a
  value. Not checked whether a CPU buffer reaches it.

The reads traced and found not reached are in
`docs/testing/gpu-tolerance/reference-cache.md`, "The reference cache".
