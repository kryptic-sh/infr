# A replayed Metal KV write does not check its position

2026-12-09.

Plan 39 S7 has the slice. Found by reading; not seen in a run.

- `check_kv_write` can only require `rows <= cap` when a tape is recorded,
  because the tape reads the position from a buffer on the GPU. A replayed
  position past the cache end writes out of bounds in every `writekv_dyn_*`
  kernel. Options: a capacity check in the replay driver before each replay, or
  a bound in the kernels. A test needs a tape that records on CI.
- Small, in the same files: the writers take `base` and `n` as `u32`, so a cache
  of 2^32 elements wraps (as on Vulkan); `topk_mask_f32` fills `kv_len` slots in
  one thread per row, slow at long context.

Not compared in that review: ggml-metal, `math::softplus` against
`deltanet_gates_f32`'s formula, and the Metal test code.
