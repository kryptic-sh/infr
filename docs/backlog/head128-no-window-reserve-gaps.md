# Head-128 models without a window can hold more split-K scratch than the reserve charges

2026-12-26.

**Tag:** placement · attention · reserve · **Blocked on:** nothing

Head-128 models without a sliding window can take split-K routes whose scratch,
or KV prepass expansion, is larger than the activation reserve prices. This
holds with and without the score-tile change; the reserve sets aside at least as
much as before it in each case.

Figures are `dense_act_reserve_for(cfg, 32_768, 128, true)` (planned arena) for
a minimal shape with the named `n_head`/`n_kv`, head 128, no window, no FFN or
layer terms, vocab 151,936, given as reserve today / before the score-tile
change (the tile-pin price, whose tile term is zero here).

- **Rows-batched grid, one KV head.** A 23-row turn at 32768 keys stays on
  split-K only with one KV head (`23 * 1` is below
  `attn_nc_fa.min_head_rows = 24`). `batched_attn_ok` admits it from 12 rows at
  8192+ keys; the 256-key chunk gives 128 chunks and
  `23 * n_head * 128 * 130 * 4` bytes of partials: 12.25 MB at 8 heads against
  10.80 / 6.41 MB, and 24.49 MB at 16 heads against 20.99 / 12.21 MB.
- **Two KV heads, deeper spans.** At 16 heads, 2 KV heads (ERNIE-4.5-0.3B's
  geometry), the worst split-K turn below the nc-FA floor is 11 rows
  (`11 * 2 = 22`), admitted by `batched_attn_ok` from 8 rows because
  `rows * nkv < 64`. At 32768 keys its 11.71 MB fit both reserves (20.99 / 12.21
  MB); at 131072 keys its 512 chunks need 46.86 MB, past both.
- **Quantized KV cache.** A non-f16 cache makes `Backend::attn_score_tile`
  report true through the prepass, but the head-128 no-window price ignores the
  tile and shortfall, so both keep the 12.21 MB base (16 heads, 2 KV heads).
  `kvdeq_k`/`kvdeq_v` need 33.55 MB for the f16 expansion, which the reserve
  does not charge (nor did it before).

**What it would take:** price the larger of the adaptive (up to 1024-key chunks)
and rows-batched (256-key, up to 1024 chunks) grids instead of the floor in
`head128_split_bound`, and `kvdeq_k`/`kvdeq_v` independently of the tile. The
arena-estimate test's model list
(`crates/infr-llama/src/seam/runner/runner_tests/arena_estimate.rs`) has no
one-KV-head head-128 no-window shape at the depths that hit the batched cap (and
builds F16 KV caches).
