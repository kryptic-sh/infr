# Short static forwards: what is left of the planning cost

2026-12-27, cut down 2026-12-28.

**Tag:** vulkan · performance

Short prompts on the RX 7900 XTX under RADV stayed behind v0.10.0 (Qwen3-1.7B
`pp4` at 0.933, Qwen3-8B at 0.946). Planning has since been made cheaper,
reusing a plan between forwards was declined, and a resident forward now submits
early, so the GPU no longer waits for the whole recording. The measurements are
in
[`vulkan-memory.md`](../internals/vulkan-memory.md#reusing-the-fusion-and-arena-plan-declined).

**Open:**

- Measure the gap to v0.10.0 again, on a build with both changes.
- Planning is now the GPU's idle gap before the first submit: nothing runs while
  a forward plans and records up to `submit.early_dispatches`. Arena placement
  (`greedy_place`) and the hashing in `collect_extra_scratch` are what is left
  of planning. Neither holds wasted work of the kind removed so far; making them
  cheaper means other data structures.
- Every static forward creates and destroys a timestamp query pool per segment
  (`open_segment_stamps`), now two segments for a forward past the early count.
  A pool reused across forwards was prototyped and not measured on its own.
- The scratch pool's map hashes its keys with the standard library's SipHash.
- Find the rest of the Qwen3-8B gap. Without the prefill Linear+Add fusion
  (`INFR_FUSE_ADD=0`) it was about 2% faster on a scratch build.
- gemma-3-1b has a gap of its own at depth, not yet traced to the arena
  ([`gemma3-deep-short-prefill-v010-gap`](gemma3-deep-short-prefill-v010-gap.md)).
