# Performance

Everything about how fast infr is, how it got that way, and how to measure it
yourself. Start here rather than in the root README — that only carries the
headline.

## What is where

- **[results.md](results.md)** — the index: what a row means, how to rebuild the
  oracle and rerun a sweep, and one summary per device. The full tables are in
  **[devices/](devices/)**, one file per device with the same columns, each row
  carrying infr t/s, oracle t/s and the ratio. Regenerate the device file after
  a perf campaign and update its summary line here.
- **[benchmarking.md](benchmarking.md)** — how to produce those numbers:
  `infr bench` / `infr compare --sweep` flag-for-flag against `llama-bench`,
  per-op GPU profiling with `INFR_PROF_OPS`, shape-itemised buckets, and the
  CPU-side `samply` loop.
- **[playbook.md](playbook.md)** — the optimization method: measure → profile →
  one lever at a time, the bottleneck taxonomy, and a long tail of dead ends
  recorded so they are not re-tried. Read before starting a perf slice.
- **[vulkan-decode-attn-chunk.md](vulkan-decode-attn-chunk.md)** — the decode
  attention split-K chunk floor: why 64 keys per chunk was the wrong floor at
  rows==1, and what it cost at shallow depths.
- **[vulkan-long-context.md](vulkan-long-context.md)** — prefill at depth (d8192
  to d65536) against llama.cpp on an RX 9060 XT under RADV, with per-op profiles
  at d32768: what grows with depth, the flash prefill's limits, and the three
  fixes of 2026-12-03.
- **[vulkan-decode.md](vulkan-decode.md)** — the decode half: grouped decode
  attention across the four GPUs, and the cache-aware ladder that picks when to
  group.
- **[kernels.md](kernels.md)** — cross-backend fast-kernel coverage: which
  weight-quant formats have a native kernel on CPU / Vulkan / Metal, and each
  backend's decode strategy.
- **[vulkan-q4k-packed-meta.md](vulkan-q4k-packed-meta.md)** — the Q4_K decode
  GEMV's packed 16-byte header load: what it buys on an AMD integrated GPU,
  where it is on by default, and why decode on a discrete card gains nothing
  from it.
- **[vulkan-uma-memory.md](vulkan-uma-memory.md)** — memory placement
  (device-local or system memory) and upload mode (direct or staged) on the
  Raphael iGPU and the RX 7900 XTX under the AMD Windows driver, and a Raphael
  iGPU and the RX 9060 XT under RADV: read bandwidth and decode GEMV time per
  placement, upload throughput, Resizable BAR, and what each would need as a
  selectable path (plan 25, S0).
- **[rdna4-amdwin/](rdna4-amdwin/README.md)** — the RX 9060 XT (RDNA4) and a
  Raphael iGPU on the AMD proprietary Windows driver: `infr tune show`, the
  tolerance gate, kernel microbenchmarks and long-context prefill profiles.
- **[cpu.md](cpu.md)** — the CPU backend's perf notes: the two-regime model
  (decode DRAM-bound, prefill cache-bound) and the native int8-quant landing
  history. Open items are in `backlog.md` § B101.
- **[vulkan-review.md](vulkan-review.md)** — multi-vendor review of the Vulkan
  backend: what is RDNA3-tuned versus genuinely portable, and the per-vendor
  gaps (Intel Arc, NVIDIA) that follow from it.

## Reading the numbers

Two things bite people:

**Ratios are against a moving target.** Every ratio is `infr ÷ llama.cpp` on
matched flags, so it shifts when _either_ side changes. A row that drops between
two snapshots may mean upstream got faster, not that infr got slower — the
provenance block in the device file under [devices/](devices/) names the exact
`llama-bench` build each snapshot used, and comparing across different oracles
is invalid.

**To ask "did WE regress?", compare infr against infr.** Build the older commit
and A/B it on the same GPU, alternating order with cooldowns between runs. The
ratio table cannot answer that question and should not be used to try; see
[playbook.md](playbook.md) for the protocol and the measurement traps
(`pp4@d4096` in particular is ordering-sensitive, and a shape-itemised profile
is the only way to confirm the timed window holds the work you think it does).
