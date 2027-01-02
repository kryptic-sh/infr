# Qwen35 resume and the ring guard: what is left

2026-11-12.

`SeamKv::written_end` records one past the highest position any execute may have
written, and replaces `cached.len()` as the high-water mark: qwen35 reuses its
recurrent state only when the two agree, and the sliding-window ring guard uses
it. When a qwen35 chain stops early, the next turn restores a snapshot of the
state taken at the previous turn's prefill boundary and prefills from there
instead of from zero. Left:

- **The MTP path's snapshot failure still fails the request** (`?`) where the
  decode loop degrades: one warning, no snapshot on that slot, and the next
  mid-chain turn re-prefills from zero. The fit counts the snapshot
  ([`kv-estimate-left`](kv-estimate-left.md)), so an auto-sized context leaves
  room for it. The refuse rung does not, since the decode loop survives its
  refusal, so an explicit `--ctx` that fills the device can still have it
  refused.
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
- [`overlap-decode-chains`](overlap-decode-chains.md) leans on rows past
  `last_written` being ignored. That is no longer true for ring and qwen35
  sessions, which now track them; re-read
  [`overlap-decode-chains`](overlap-decode-chains.md) with that in mind before
  building it.
- The DiffusionGemma "Paris" coherence tests in
  `tests/cpu_backend/diffusion_gemma.rs` have not been re-run since the seeded
  RNG changed (every even seed, the default 42 included, now draws a different
  stream); the model is not on the dev machine.

More than one snapshot per slot is planned in
[conversation-checkpoints](../plan/conversation-checkpoints.md).
