# Remaining masked-V NaN exposures (Vulkan partial-tile diagonals)

2026-11-30.

**Kind:** an accuracy gap found by reading code during the `attn_nc_fa` GQA tile
review, not observed in a model run. **Mostly fixed**
(`rdna4-linux/masked-v-nan`, then the Metal flash whole-tile guards on
2026-12-03, and the Metal vector/decode `attnvec_body`/`attnvec_q_body` plus
8-row flash diagonal per-row `pw != 0` guards on 2026-12-30, awaiting macOS CI
verification); what is left is the Vulkan coopmat partial-tile diagonal below. A
key the causal, window or `kv_len` mask removes gets probability exactly 0, but
the kernels added `0 · V` for it, so a non-finite V value at such a position
(`0 · inf = NaN`, `0 · NaN = NaN`) turned the whole output row into NaN, where
the reference never reads that value.
[`deep-igpu-float-rerun`](deep-igpu-float-rerun.md), the iGPU's deep-prompt NaN,
turned out not to be this: it is the AMD Windows driver's `tanh`.

- **Left open: the Vulkan coopmat prefill, a key masked for part of a tile.** P
  is a coopmat operand, so a key masked for some rows of a flash subgroup's 16
  rows and live for others (in the flash `-DSTAGE` builds, of the whole tile; in
  `attn_pv`, of its 64-row tile, which includes a window edge inside the tile)
  still multiplies its V by P = 0 in the rows it is masked for. A non-finite V
  there makes those rows NaN although the reference computes them finite; the
  rows it is live for are non-finite in the reference too. The split-K partials
  hit the same span another way: a row with no live key in a split (its position
  before the split's start) gets p = exp(0) = 1 for every key of the split, and
  the combine's weight of 0 does not cancel a NaN. Closing it needs a per-row
  select in the P·V step, which coopmat does not give: a scalar P·V for the
  diagonal tile (not bit-identical to the coopmat sum), or a recompute of such a
  tile on a non-finite result. `attn_flash_cm8` (8x8x16 tiles) has the same span
  over its whole tile, up to 64 rows: P·V there is a coopmat product too.
- **Not exposed:** the per-row split-K decode and small-batch kernels walk only
  each row's live keys: `attn_partial.comp` clamps the chunk to
  `[max(base, lo), qpos1)` and `attn_decode.comp` loops over `[j0, j1)` inside
  `[lo, kv_len)`. Metal's `attnvec_body`, `attnvec_split_body`,
  `attnvec_q_body`, `attnflash_f16kv`, `attnflash2_f16kv_t`,
  `attnflash2_f16kv_rego_t`, `attnflash2_q8kv_t`, and `attnflash2_gqa_f16kv_t`
  skip `pw == 0` on edge/diagonal blocks and decode blocks
  (`crates/infr-metal/tests/parity/attention.rs`,
  `crates/infr-metal/tests/parity/attention_decode_split.rs`,
  `crates/infr-metal/tests/parity/attention_gqa.rs`). On `attnflash2`
  edge/diagonal blocks, a live key whose `2^15`-scaled weight underflows to `0`
  in `half` (`< 2^-40`) also skips its V load, while interior blocks still carry
  it through the MMA. The CPU attention
  (`crates/infr-cpu/src/exec/attention.rs`, `attend`) scores and sums only
  `[lo, abs]` per query row.
