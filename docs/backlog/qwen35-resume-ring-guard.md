# Qwen35 resume and the ring guard: what is left

2026-11-12.

`SeamKv::written_end` records one past the highest position any execute may have
written, and replaces `cached.len()` as the high-water mark: qwen35 reuses its
recurrent state only when the two agree, and the sliding-window ring guard uses
it. When a qwen35 chain stops early, the next turn restores a snapshot of the
state taken at the previous turn's prefill boundary and prefills from there
instead of from zero. Left:

- **Temperature-0 output can depend on where a chain stopped.** A resumed turn
  re-prefills the previous reply as a batch, where plain reuse had fed it token
  by token; the batched DeltaNet kernels chunk from the dispatch's first row, so
  logits differ at about 1e-5..1e-4 and a near-tie can sample differently.
  Bit-identity across turn splits did not hold before either.
- **Untested:** the `seed_from` high-water change, and the snapshot under a real
  VRAM refusal (the test injects one through a wrapping backend, because no knob
  makes the guard refuse a chosen allocation). The qwen35 chain and snapshot
  tests are `#[ignore]` and need a device whose `max_decode_chain` is at least
  2; the iGPU's watchdog caps it at 1, so there they print a skip naming the
  reason (`with_q35_vulkan`), and they run only on the RX 7900 XTX.
- **DiffusionGemma:** run `diffusion_gemma_decode_matches_oracle` again. It has
  not been run since the seeded RNG changed, which gives its seed another
  stream.

More than one snapshot per slot, and the MTP path's snapshot failure, which
still fails the request, are planned in
[conversation-checkpoints](../plan/conversation-checkpoints.md).
