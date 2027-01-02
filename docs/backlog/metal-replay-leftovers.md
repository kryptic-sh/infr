# Metal: what the slice written without a Mac left

2026-11-12.

The Metal slice was written on Linux, cross-linted for `aarch64-apple-darwin`
and first compiled and run by the macOS CI jobs. Its tests also pass on a
contributor's M3 Pro (`docs/backends/metal.md`, "Runs on Apple hardware"). A
test that samples a llama-family model there is
[metal-parity-through-ci](../plan/metal-parity-through-ci.md) S2. Left:

- **Scratch buffers never shrink** while the backend lives; each tag keeps a
  buffer under twice its largest request.
- **A chain that returns fewer ids than asked** (reachable only when another
  thread's `compile` on the same backend drops the tape under it) leaves
  `written_end` overstated, costing a qwen35 re-prefill.
- **`replay_fp` now hashes `MetalBuffer::uid`** instead of wrapper addresses; no
  test, because address reuse cannot be forced.
- **`x_stride` support differs by backend:** `Op::QkNorm` takes one on Metal
  only; CPU and Vulkan refuse it. No emitter asks for it. `QkNormRope` reads
  `x_head_stride` on all three.
