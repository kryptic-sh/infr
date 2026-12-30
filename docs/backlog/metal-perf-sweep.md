# Q2_K and Q3_K: `kernels.metal.kquant_native` on and off are unmeasured

2026-12-12.

**Tag:** metal · perf · **Blocked on:** a Mac

Both `Q2_K` and `Q3_K` read natively on Metal by default (the K-quants are gated
by `kernels.metal.kquant_native`), though pull request 45 measured native 2% and
8% slower. No standard sweep has run both values on an M3 Pro: run
`infr compare --standard --dev MTL0` on `Q2_K` and `Q3_K` files with
`--set kernels.metal.kquant_native=true|false` (or
`INFR_METAL_KQUANT_NATIVE=1|0`), and put the cells and raw t/s on
[`apple-m3-pro-metal.md`](../perf/devices/apple-m3-pro-metal.md).
