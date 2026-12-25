# Head-128 models without a window can hold more split-K scratch than the reserve charges

2026-12-26.

**Tag:** placement · attention · reserve · **Blocked on:** nothing

Head-128 models without a sliding window can take split-K routes whose
scratch, or KV prepass expansion, is larger than the activation reserve prices;
this holds with and without the score-tile change, and the reserve sets aside
at least as much as the price before the score-tile change in each case.

Figures are `dense_act_reserve_for(cfg, 32_768, 128, true)` on the default
planned-arena path, for a minimal shape with the named `n_head`/`n_kv`, head 128
both dims, no window, no FFN or layer terms, and vocab 151,936. The reserve is
today's no-score-tile price; before the score-tile change is the tile-pin
price, whose head-128 no-window tile term is zero.

- **Rows-batched grid, one KV head.** A 23-row turn at 32768 keys stays on
  split-K only with one KV head (`23 * 1` is below `attn_nc_fa.min_head_rows =
24`). `batched_attn_ok` admits it from 12 rows at 8192+ keys; the 256-key
  chunk gives 128 chunks and `23 * n_head * 128 * 130 * 4` bytes of partials:
  12,247,040 (12.25 MB) at 8 heads against 10,799,756 (10.80 MB) from the
  reserve and 6,410,956 (6.41 MB) before the score-tile change; 24,494,080
  (24.49 MB) at 16 heads against 20,991,769 (20.99 MB) from the reserve and
  12,214,169 (12.21 MB) before the score-tile change. With two KV heads,
  `23 * 2 = 46` clears the nc-FA floor and that tier holds no split partials.
- **Two KV heads, deeper spans.** At 16 heads, 2 KV heads (ERNIE-4.5-0.3B's
  geometry), the worst split-K turn below the nc-FA floor is 11 rows (`11 * 2 =
22`), admitted by `batched_attn_ok` from 8 rows because `rows * nkv < 64`.
  At 32768 keys its 11,714,560 bytes (11.71 MB) fit both reserves (20.99 MB
  from the reserve, 12.21 MB before the score-tile change); at 131072 keys its
  512 chunks need 46,858,240 bytes (46.86 MB), past both. From 12 rows
  (`12 * 2 = 24`) nc-FA takes it.
- **Quantized KV cache.** A non-f16 cache makes `Backend::attn_score_tile`
  report true through the prepass, but the head-128 no-window price ignores
  the tile and shortfall, so both keep the 12,214,169-byte base (16 heads, 2 KV
  heads). `kvdeq_k`/`kvdeq_v` need 33,554,432 bytes (33.55 MB) for the f16
  expansion, which the reserve does not charge (nor did it before the
  score-tile change).

**What it would take:** price the larger of the adaptive and rows-batched grids
with their chunk caps (1024-key adaptive chunks, 256-key batched chunks up to
1024 chunks) instead of the 63-row, 33-chunk floor, and price
`kvdeq_k`/`kvdeq_v` independently of the tile allowance. The router mirror
([`arena-estimate-router-mirror`](arena-estimate-router-mirror.md)) needs its
`kv_q8`/`q8_eff` and prepass terms first; its model list has no one-KV-head
head-128 no-window shape at the depths that hit the batched cap.
