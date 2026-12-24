# Windows: small leftovers

2026-09-23.

- **The first submit cap costs about 5% decode on small models** on the
  integrated GPU (docs/perf/devices/raphael-amdwin-ddr5-6000-64gb.md). It guards
  a large model's first forward, before the splitter has measured anything, and
  the splitter only lowers it. A cap per model needs watchdog evidence like the
  one it was set from (docs/backends/igpu.md).
- **No read-ahead hint at model load:** `WillNeed` is `cfg(unix)`. Measure
  `PrefetchVirtualMemory` on a cold cache (plan 05, item 3).
- **Does CI ever take `link_blob`'s hard-link arm?** `windows-smoke` restores
  the model cache, so only on a cache miss. Look for its `warn!` in such a log.
- **`bandwidth_probe` is unsafe on a small integrated GPU** and needs a small
  workload of its own. `interconnect_probe` waits on cross-process sharing.
- **The bounded benches cover little** (docs/setup.md, "Bounded iGPU
  benchmarks"): no discrete profile, cooperative matrix, or K-tile and DeltaNet
  variant that needs more shared memory. One cold expert-GEMM sample ran past
  its budget and has no figure.
- **`cargo nextest` at default parallelism runs out of commit**
  (`os error 1455`); the workspace passes with `--test-threads=1`. Limit the
  heavy tests with a nextest group.
