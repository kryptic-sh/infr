# Streamed qwen35 prefill runs layer-major with no test

2026-12-21.

A dense qwen35 (gated DeltaNet) model that overflows VRAM gets
`Backend::dense_paged()`, and with it layer-major prefill by default
(`paging.layer_major.unwrap_or(streaming)`): the only architecture gate at both
`layer_major_prefill` call sites in `seam/runner/prefill.rs` and
`seam/runner/decode.rs` is `!e2b`, and `dense_stream_groups` streams every
layer's FFN groups, DeltaNet layers included. Nothing tests it: the Vulkan
layer-major identity test,
`gpu_seam_dense_stream_prefill_layer_major_matches_chunk_major`
(`tests/cpu_backend/dense_stream.rs`), runs Qwen3-1.7B only. A chunk-order
mistake in the conv/S state carried between chunks inside one layer would go
unseen.

- **The work:** the same identity test (layer-major against chunk-major, bit for
  bit, forced streaming) on a qwen35 model, run on the RX 9060 XT
  (linux-9060xt); or a gate refusing layer-major for recurrent layers if it
  fails.
- **Evidence:** read from the tree at `3bac5cd7` in the runner-seams R1 review;
  not run.
