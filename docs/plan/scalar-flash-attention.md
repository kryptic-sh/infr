# Attention on cards without cooperative matrices

**Status:** planned (2027-01-02).

**Goal:** short turns and long prompts at depth keep up with llama.cpp on the
integrated AMD and Intel GPUs, the MX550, GCN cards, and on a card nobody has
measured yet.

## What exists today

- **Limits from another class of card.** For fewer than 64 rows,
  `small_m_deep_covers` and `batched_attn_ok`
  (`crates/infr-vulkan/src/adapter/choose.rs`) use the faster kernels only from
  `attn_flash.min_kv_deep` and `attn_mrows.min_kv` keys on. The integrated Xe1
  and the Raphael under Windows have lower limits of their own in
  `tuning/table.toml`, the MX550 for `attn_mrows` only, since that kernel beat
  `attn_nc_fa` at 4k there. The Raphael under RADV, GCN and every unmeasured
  card take the defaults. The discrete Xe1 has lower `attn_mrows` limits.
- **The Raphael under RADV at 4k** (its device page, infr over llama.cpp):
  Qwen3-0.6B reaches 0.66 at 4 rows, 0.61 at 8 and 0.48 at 16, with nearly the
  same t/s at 8 and at 16 rows.
- **Long prompts.** `attn_nc_fa.comp` reads the whole K and V for every tile of
  rows, uses no subgroup operations and adds up through shared memory.
  `docs/perf/vulkan-long-context.md` has it at 94% of the Raphael's prefill at
  32k. It also records why a split over the keys was not built. Tiles over the
  query heads of one KV group are built and on (`attn_nc_fa.gqa_heads`), with
  little gain.
- Related items:
  [`cross-tier-attention-defaults`](../backlog/cross-tier-attention-defaults.md)
  (the defaults, on the RX 7900 XTX),
  [`xe1-mx550-beat-llama`](../backlog/xe1-mx550-beat-llama.md),
  [`long-context-prefill-audit`](../backlog/long-context-prefill-audit.md),
  [`tunable-shape-cells-behind`](../backlog/tunable-shape-cells-behind.md).

## Slices

1. **N0: measure on current main.** pp4, pp8, pp16 at 4k and 16k, and `pp512` at
   16k and 32k, with attention's share per op and llama.cpp beside it.
   Qwen3-0.6B on the Raphael (RADV) and the Xe1. The Raphael stops at 16k: its
   32k runs take most of an hour and have timed out. The MX550 runs 4k only,
   since 16k does not fit its 2 GB. Cells within 5% drop out. The Raphael read
   61 against llama.cpp's 79 t/s at `pp512@d16k` and 64 against 92 at `pp4@d4k`
   (Qwen3-0.6B `Q4_K_M`); never let a timeout kill `infr` mid-submit
   (`docs/backends/igpu.md`).
2. **N1: limits for the Raphael under RADV.** Alternate runs of
   `attn_flash.min_kv_deep`, `attn_mrows.min_kv` and `min_rows` around the
   values of the Windows row. `docs/kernel-tuning/attention.md` already has
   `min_rows` 2 losing at 2 rows and winning at 3 and 4 at 16k there, so start
   from 3.
3. **N2: a default for the class.** If N1 and the existing rows agree, give
   cards without cooperative matrices a default of their own, so that an unknown
   one does not take the RX 7900 XTX's. Cards with cooperative matrices keep
   their routes, shown by the tuning snapshots.
4. **N3: the tile of `attn_nc_fa`.** One lever at a time, each a tuning
   parameter, off until measured: the softmax reduced by subgroup operations
   with a pinned width, fewer barriers, scores kept in registers, f16 scores
   where the accuracy holds. Measured on the three cards of N0, and on the Xe1
   also `gemma-3-1b-it` at `pp16k@d0`, which read 1.247x of llama.cpp on
   2027-01-02 (`docs/perf/devices/xe1-anv.md`), so its loss is no longer a
   reason for this step. What `e3157fa9` did not ship (the diagnosis is in
   `docs/kernel-tuning/attention.md`, `attn_nc_fa.rows`; both figures are from
   before it cut the hd=128 BM=32 tile to 27,520 bytes): `BN = 32` in place of
   `64u` (about 22.4 KB shared, 2 workgroups an SM on the MX550), 4 to 5
   barriers per block instead of 15, and higher `4×4` / `4×8` register blocking.
   The subgroup and f16 variants need tolerance rows first.

## Accuracy and other cards

Another route or another reduction changes the order of the sums. N1 to N3 each
run the tolerance cases that name the route, shallow and deep, on the card they
change. N3's variants are builds of their own, and the SPIR-V of the existing
ones stays identical.

## Risks

- N1 may close most of the gap with one row, and N3 may not be worth it then.
- The Raphael's watchdog limits how much one submit may do
  (`docs/backends/igpu.md`).
