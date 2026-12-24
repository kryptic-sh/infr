# The staged flash builds' 32-row tile does not fit 32 KB of shared memory

2026-11-30.

**Kind:** defect, found by review, predates
[`masked-v-nan-left`](masked-v-nan-left.md)'s fix, not seen on hardware. The
opt-in `-DSTAGE` flash builds (`attn_flash_partial_stage_bm32`,
`attn_flash_partial_deq_*_bm32`, `attn_flash_warp_deq_*_bm32`, taken with
`attn_flash.stage` or `attn_flash.dequant`) hold 908 B of tile scratch per row
plus a 4096 B slab: 33152 B at `BM=32`, past the 32 KB a MoltenVK device offers.
The tile pick (`attention_prefill_flash`) sizes the tile with
`FLASH_SHARED_PER_ROW` (972, the default builds' need) and falls back to the
32-row tile without checking that it fits; the `use_flash` gate the constant's
doc used to name, and the recorder comment's "the transformer skips flash
entirely when even bm=32 won't fit", are not in the tree. So on such a device
the staged build is chosen and its pipeline would fail to create. Gate the flash
path on the tile it will take fitting, the staged builds on their own need, or
shrink the slab for the 32-row tile.
