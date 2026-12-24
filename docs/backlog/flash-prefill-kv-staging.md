# Two attention-at-depth kernels never built

2026-12-03.

- A double-buffered 64-key K and V tile in shared memory, copied with coalesced
  `uvec4` loads, V of block b behind QK and K of b+1 behind the softmax:
  bit-identical, behind a switch, kept only where it wins. Measure it against
  `attn_flash_sg`, not the warp kernel.
- `attn_partial_mrows` with a 1,024-key chunk for 4 to 8 rows: only if
  [`short-turns-at-depth`](short-turns-at-depth.md) still shows a loss there.
  Lowering `attn_mrows.min_rows` loses on the RX 7900 XTX and wins on Xe1, MX550
  and Raphael.
