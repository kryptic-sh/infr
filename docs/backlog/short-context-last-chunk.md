# A short context can cost a prompt's last chunk the coopmat kernel

2026-12-28.

A session whose context is below the KV padding floor (`attn_flash.min_kv_deep`,
`Backend::kv_row_align`) keeps the rows it asked for. The coopmat prefill
kernels read whole tiles of keys (`FLASH_KV_TILE` for the flash kernels,
`NONFA_KV_TILE` for the non-FA tier), and the route is chosen per dispatch
(`static_route_with`), from the keys that dispatch attends. So a chunk whose key
count, rounded up to the tile, passes the cache loses the coopmat kernel as a
whole, up to all the rows of a prefill chunk, not only its last partial tile
(`flash_gate`, `nonfa_gate`). From 64 rows up it then runs on split-K past 512
keys and on the scalar `attn_kv` up to there (`split_chunk`, `split_ok`).

Seen at d14722d93 with `infr serve`, Qwen3-0.6B Q4_K_M, RX 7900 XTX, RADV, Mesa
26.3.3: a second prompt of 990 tokens after a cached first message took 65 ms of
device time at `--ctx 1000` against 41 ms at `--ctx 1024`. gemma-3-1b and
LFM3-1.7B take `attn_qk_warp` and `attn_pv_warp` only when padded (pp128 and
pp1000 at depth 0).

`infr bench` rounds its own context up (`SeamModel::bench_ctx`); a chat or
server session does so only for a context that is already deep.

## What it would take

Padding every session was tried in 0dd0ad6a and undone in a69f721f5: short
contexts then fit the f16-operand coopmat read too, and the prompt tail moved
off f32 attention. A fix has to keep the test that pins this,
`a_context_short_of_the_deep_floor_keeps_its_prefill_tail_on_f32_attention`
(`crates/infr-llama/tests/gpu_tolerance.rs`), for example by padding only where
the tile's build computes in f32.
