# Streamed VRAM fit: charge KV cache before the block cache

2026-12-30.

**Parked branch:** `origin/rdna4-linux/streamed-fit` (`fcfd9fc0b`, 1 commit).

Fixes resident and streamed VRAM fit across `seam/stream_fit.rs`, `kv_size.rs`,
`kv_spill.rs`, `placement/layer_major.rs`, `bda_arena.rs`, and
`staging/pricing.rs` so weight-load pricing replays arena first-fit upload units
in tensor order and streamed fits charge the layer-major residual and KV cache
before the block cache (preventing a small context from losing room for its KV
cache).

**What is left:** rebase `rdna4-linux/streamed-fit` onto current `main`, finish
independent review, measure streamed model fit on real hardware (e.g. a 16 GB
card with Qwen3.8-27B), and pass full gates.
