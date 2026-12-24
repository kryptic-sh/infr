# The expert kernels copy their grid table for every output row, which dominates Iq1S and Iq1M on the MX550

2026-12-24.

**Tag:** vulkan · perf · nvidia · moe

`real_dims_all_grid_formats` fails its time limit (`DISPATCH_LIMIT_US`) on the
MX550 (driver 620.85.02) for the Iq1S and Iq1M gate dispatches, at 4.2 to 4.4
ms; all 112 banks match the host. Running out of memory hid this before.

**Cause:** `grid_init()` copies the whole table into shared memory in every
workgroup, and `native_gemv_id_multi.comp` runs one workgroup per output row.
The fastest of three alternated runs under `gatr perf`, 8 experts, against a
timing-only build that copies just the first 64 words:

| Format | Table  | gate, copy / none | down, copy / none |
| ------ | ------ | ----------------- | ----------------- |
| Iq1S   | 16 KB  | 2348 / 670 us     | 7421 / 929 us     |
| Iq1M   | 16 KB  | 2372 / 710 us     | 7514 / 997 us     |
| Iq2S   | 8 KB   | 1062 / 697 us     | 3069 / 741 us     |
| Iq2Xs  | 4.5 KB | 702 / 671 us      | 1576 / 744 us     |
| Iq2Xxs | 2.5 KB | 691 / 710 us      | 922 / 706 us      |

The driver's statistics give a stack of 0 for each kernel and a local memory of
0, but for one implausible 2^36 bytes on Iq1S, so nothing points to a spill. The
test times one dispatch after one warm-up and reads above the 2.4 ms here,
probably from lower clocks.

**To do:** keep the table in a buffer that is read directly, as the comment on
`native_id_sg_choice` proposes, or give a workgroup more output rows, which that
comment records as a loss for the gate shape on another card. Either is a kernel
change: bit identity against today's build, then timing on every device class.
The limit is not raised or skipped before that.
