# Short static forwards: what is left of the planning cost

2026-12-27, cut down 2026-12-28.

**Tag:** vulkan · performance

On the RX 7900 XTX under RADV, short prompts stayed behind v0.10.0 (Qwen3-1.7B
`pp4` at 0.933, Qwen3-8B at 0.946). Planning has since been made cheaper, and
reusing a plan between forwards was declined. The measurements and the host time
left per forward, by part, are in
[`vulkan-memory.md`](../internals/vulkan-memory.md#reusing-the-fusion-and-arena-plan-declined).

**Open:**

- Measure the gap to v0.10.0 again, on a build with the planning changes.
- Recording is the largest host cost left per forward; arena placement
  (`greedy_place`) and the hashing in `collect_extra_scratch` are what is left
  of planning. Neither holds wasted work of the kind removed so far; making them
  cheaper means other data structures.
- Find why Qwen3-1.7B `pp4` shows no gain once the card is up to speed, where
  gemma-3-1b and Qwen3-0.6B do.
- Find the rest of the Qwen3-8B gap. Without the prefill Linear+Add fusion
  (`INFR_FUSE_ADD=0`) it was about 2% faster on a scratch build.
- gemma-3-1b has a gap of its own at depth, not yet traced to the arena
  ([`gemma3-deep-short-prefill-v010-gap`](gemma3-deep-short-prefill-v010-gap.md)).
