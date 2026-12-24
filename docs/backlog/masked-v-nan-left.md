# Remaining masked-V NaN exposures (partial-tile diagonals, Metal vector/decode, Mac occupancy)

2026-11-30.

**Kind:** an accuracy gap found by reading code during the `attn_nc_fa` GQA tile
review, not observed in a model run. **Mostly fixed**
(`rdna4-linux/masked-v-nan`, then the Metal half on 2026-12-03); what is left is
a key masked for part of a tile, below. A key the causal, window or `kv_len`
mask removes gets probability exactly 0, but the kernels added `0 · V` for it,
so a non-finite V value at such a position (`0 · inf = NaN`, `0 · NaN = NaN`)
turned the whole output row into NaN, where the reference never reads that
value. [`deep-igpu-float-rerun`](deep-igpu-float-rerun.md), the iGPU's
deep-prompt NaN, turned out not to be this: it is the AMD Windows driver's
`tanh`.

- **Left open: the coopmat prefill, a key masked for part of a tile.** P is a
  coopmat operand, so a key masked for some rows of a flash subgroup's 16 rows
  and live for others (in the flash `-DSTAGE` builds, of the whole tile; in
  `attn_pv`, of its 64-row tile, which includes a window edge inside the tile)
  still multiplies its V by P = 0 in the rows it is masked for. A non-finite V
  there makes those rows NaN although the reference computes them finite; the
  rows it is live for are non-finite in the reference too. The split-K partials
  hit the same span another way: a row with no live key in a split (its position
  before the split's start) gets p = exp(0) = 1 for every key of the split, and
  the combine's weight of 0 does not cancel a NaN. Closing it needs a per-row
  select in the P·V step, which coopmat does not give: a scalar P·V for the
  diagonal tile (not bit-identical to the coopmat sum), or a recompute of such a
  tile on a non-finite result.
- **Left open: a key the Metal flash kernels mask for PART of a tile.** The
  causal diagonal (live for the later rows of the 8-row tile) still multiplies
  its V by P = 0, exactly the coopmat case above. It is smaller than it reads: a
  key inside `[lo_min, abs_max]` is always a WRITTEN cache row
  (`abs_max <= pos + rows - 1 <= kv_len - 1`), never an unwritten or padded one,
  so it cannot re-open the exposure this item reports — only a non-finite value
  in a row the model wrote. Closing it needs a per-row mask in the V fragment.
- **Owed to a Mac measurement: the scratch costs 512 B of threadgroup memory.**
  The hd128/256 coop prefill kernel goes from 8 KB to 8.5 KB, which may drop it
  from four threadgroups per core to three — the kernel was chosen on occupancy
  (the file's own note). Measure `infr bench` on a Mac; a 128 B per-threadgroup
  scratch is the alternative if it costs.
- **Untested instantiations of the changed body:** the hd64 and hd256 builds and
  `attnflash2_q8kv_hd64` share it and no test runs those compile-time shapes.
- **Left open, not changed: the Metal vector/decode family** (`attnvec_body` in
  `attention.metal`, `attnvec_q_body` in `kv_cache.metal`). Its 32-key block
  clamps to the newest key and masks in the softmax, so it reads the V of keys a
  window edge masks inside the block, and (for rows > 1) of keys after a row's
  own causal end: the same `0 × non-finite` exposure, on the decode path. A
  `pw == 0` skip on the V term is the shape of the fix.
- **Not exposed:** the per-row split-K decode and small-batch kernels walk only
  each row's live keys: `attn_partial.comp` clamps the chunk to
  `[max(base, lo), qpos1)` and `attn_decode.comp` loops over `[j0, j1)` inside
  `[lo, kv_len)`. The CPU attention (`crates/infr-cpu/src/exec/attention.rs`,
  `attend`) scores and sums only `[lo, abs]` per query row.
