# Remaining masked-V NaN exposures (partial-tile diagonals, Metal vector/decode)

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
- **Not timed: the single-simdgroup kernel** (`attnflash_f16kv`, for head widths
  without a cooperative build) still masks per fragment in its innermost loop.
  The f16 cooperative kernels did too, and lost 16% to 59% of their speed at a
  depth of 16,384 on an M3 Pro (three models); they now mask only the KV blocks
  at an edge (`flash_pv`). Time it on a model with such a head width before
  changing it.
- **HYPOTHESIS, not shown: a missing barrier in `flash_v_frag`.** It writes its
  scratch for the next piece with no barrier after the `simdgroup_load` of the
  piece before; Vulkan's version has one there on purpose
  (`attn_flash_vtile.glsl`). No test has shown a wrong value.
- **What `served` shows in the Metal NaN test:** that a pipeline was built, not
  that it was dispatched, and the routing builds candidates to ask for their
  size. `assert_kernel_dispatched` would say which kernel ran.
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
