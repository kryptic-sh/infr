# What the placement probe leaves

2026-12-01.

**Kind:** open items of the `uma_probe.rs` S0 probe
(`docs/internals/vulkan-memory.md`). The measurements, the decision they support
(add both parameters, every path kept, rows from this probe) and the zero-copy
requirements are in `perf/vulkan-uma-memory.md`.

- **Unexplained: the MX550's `device_local/staged_today` arm reads at 68.3 GB/s
  inside the timed rounds**, against 86.6 to 91.5 in the workgroup sweep on the
  same arm before them and 88.5 for the same buffer kind in
  `device_local/staged`. Its GEMVs match. Not investigated.
- **Unexplained: the XTX's f32 GEMV is 1.2 to 2.1 times faster on the
  `device_local/staged` arm's buffer** than on the `staged_today` and `direct`
  arms' (same kernel, bit-identical output, every round). Allocating an extra 1
  GiB of weights first changed nothing, so it is not arena-block order. The int8
  path decode takes on that card is not affected. Not investigated further.
- **Owed:** an NVIDIA integrated GPU; Intel under its Windows driver or the `xe`
  kernel driver; other RADV integrated GPUs (one Raphael measured); whether
  importing a copy-on-write mapping pins private copies of its pages, doubling
  the model's memory (not measured). The XTX drives the desktop, so its read
  spreads reached 49%.
