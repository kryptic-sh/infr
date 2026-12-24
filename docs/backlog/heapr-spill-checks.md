# Memory spill: one path unrun, one test that failed once

2026-12-15.

- **The spill of `make_buf_ex_once` on unified memory** (a buffer that no longer
  fits the device-local heap goes to the other one) was taken 0 times in plan 36
  S5's runs on Raphael under the AMD Windows driver, and no test forces it
  there. Write one that fills the heap past the margin and asserts `spilled`.
- **`overflow_spills_the_minimum_when_nothing_fits`** failed once on the RX 7900
  XTX: 67108864 bytes placed in device memory against a price of 33554432, with
  1036 MiB of room. It passed on every rerun. Taken as live-budget movement
  between pricing and placing; not proven. If it recurs, log both readings.
