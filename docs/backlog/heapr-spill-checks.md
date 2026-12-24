# Memory spill: one path unrun, one test that failed once

2026-12-15.

- **The spill of `make_buf_ex_once` on unified memory** (a buffer that no longer
  fits the device-local heap goes to the other one) was taken 0 times in the
  closed plan 36 S5's runs on Raphael under the AMD Windows driver, and no test
  forces it there. Write one that fills the heap past the margin and asserts
  `spilled`.
- **`overflow_spills_the_minimum_when_nothing_fits`** failed once on the RX 7900
  XTX: 67108864 bytes placed in device memory against a price of 33554432, with
  1036 MiB of room. It passed on every rerun. Taken as live-budget movement
  between pricing and placing; not proven. If it recurs, log both readings.

Two more device tests have no recorded run since the allocator changed:
`near_the_budget_a_block_is_sized_to_the_request` (`pool::gpu_tests`) on the RX
7900 XTX, and `a_guard_refusal_drains_the_cache_and_then_succeeds` on the
Raphael iGPU under RADV on the final settle code (it passed there under AMD
Windows on 2026-12-22).
