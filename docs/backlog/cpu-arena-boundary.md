# Smaller infr-core findings

2026-11-11.

- **`cpu_arena_plan` (`hostmem.rs`) has no headroom in its fit test.** It
  returns `Skip::Fits` when `pageable <= available`, a deliberate choice with a
  unit test pinning it, while the arena it would otherwise size keeps headroom
  free. A model that just fits stays on mmap and competes with KV, activations
  and the repack cache for the same RAM. Changing it needs a measurement (a
  model that just fits, mmap against arena).
- **`fnv1a` (`kernel_cache/envelope.rs`) is not FNV-1a.** It multiplies by
  `0x1000_0000_01b3` rather than the published 64-bit prime `0x100_0000_01b3`
  used by `infr-vulkan/build/codegen.rs` (the doc comment is now fixed).
  Harmless, as one function writes and checks; the right prime would drop every
  stored cache. Switch to the published prime when `FORMAT_VERSION` changes
  anyway (`scripts/refcache-payload-hashes.py` copies the multiplier).
