# What the GPU tests skip on a 2 GB card

2026-11-30, updated 2027-01-02.

**Kind:** coverage gap. On the MX550 a test that needs Qwen3-1.7B or LFM3-1.7B
resident skips on `placement_room::resident_floor` (the weights, the upload
staging, `POST_KV_DEVICE_RESERVE` and `RESIDENT_LOAD_ALLOWANCE`): both models
need 1.64 GB there, against an `alloc_room` of 1.55 GB on a backend opened alone
and 1.36 GB beside `cpu_backend`'s reader.

Four dense-stream tests no longer lose their streamed leg that way: where the
resident leg does not fit, the streamed one is held to the CPU reference
(2026-12-12). Still open:

- **The Qwen3-1.7B half of `gpu_seam_dense_stream_holding_every_block_replays`**
  skips, because `paged_run_need` charges the upload ring as device memory (1.91
  GB priced) while the dense stream places it in host memory there. The run
  would place about 1.27 GB. Pricing the ring through `pager_ring_vram_bytes`
  would likely let it run, but five other tests share the helper, so measure
  first.
- **Still skipped whole:** `gpu_seam_lfm3_decode_replays_from_one_recording`,
  `gpu_seam_tolerance_lfm3_q4`, `gpu_seam_tolerance_lfm3_f16` and
  `gpu_seam_resident_upload_releases_mapped_pages`; in `max_vram_tests` every
  test at `SPILL_ROOM` (under 1880 MiB is free with the reader open), the
  spilled-logits test, and the two streamed-spill tests where their room is past
  what is free. The `clamped_sweeps` rooms up to 3200 MiB run at the card's own
  room instead, and pass.
- **Test nits:** four of the five `STREAM_CACHE` constants in
  `cpu_backend/dense_stream.rs` are the same 200 MiB and want to be one (the
  fifth is 8 GiB, for Qwen3-14B Q8_0), and each fallback test takes two
  `settled`-backed room readings where one `VramRoom::now()` would price both.
- **`RESIDENT_LOAD_ALLOWANCE` is stated, not derived.** On the MX550
  (2026-11-30) a resident Qwen3-1.7B Q4_K_M run used about 0.14 GB that is
  neither the file's bytes nor the staging, slightly more than the allowance. A
  model whose floor fits by less than that is refused after its weights, as a
  failure and not a skip.

The room figures reconcile: the driver reports a heap of 2.24 GiB; less 352 MiB
idle use, about 205 MiB for each open backend and `memory.guard_headroom_mib`
(256 MiB), that is the 1.55 GB and the 1.36 GB above.
