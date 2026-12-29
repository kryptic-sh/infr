# Metal: what the slice written without a Mac left

2026-11-12.

The Metal slice was written on Linux, cross-linted for `aarch64-apple-darwin`
and first compiled and run by the macOS CI jobs. Its tests also pass on a
contributor's M3 Pro (`docs/backends/metal.md`, "Runs on Apple hardware"). Left:

- **No test samples a llama-family model on Metal**: now
  [metal-parity-through-ci](../plan/metal-parity-through-ci.md) S2. The
  `metal::` tests of `crates/infr-llama/tests/cpu_backend/` decode Llama-3.2-1B
  greedily where its file is present.
  `a_step_uniform_reaches_both_sampler_slots` covers the runner side on any OS.
- **Scratch buffers never shrink** while the backend lives; each tag keeps a
  buffer under twice its largest request.
- **A chain that returns fewer ids than asked** (reachable only when another
  thread's `compile` on the same backend drops the tape under it) leaves
  `written_end` overstated, costing a qwen35 re-prefill.
- **`replay_fp` now hashes `MetalBuffer::uid`** instead of wrapper addresses; no
  test, because address reuse cannot be forced.
- **`x_stride`:** CPU and Metal `QkNorm` and `Rope` refuse a non-zero one.
  Vulkan refuses it on those ops and, on `QkNormRope`, together with
  `freq_factors`; `QkNormRope` uses a `2*hd` head offset on CPU and Vulkan and
  `x_stride/n_head` on Metal, which agree for the only emitter.
- [metal-parity-through-ci](../plan/metal-parity-through-ci.md) S11 (a DeepSeek
  MoE layer on Metal) could be written blind, since a no-model CPU parity test
  would check it in the macOS job, but it is a router-shader feature and was not
  started.
