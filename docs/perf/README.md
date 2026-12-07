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

## Device pages

Every page in [devices/](devices/) is written the same way, so a reader can find
the same fact in the same place on any of them.

**Ownership.** A page describes one machine's hardware, and only a session
running on that machine edits it: it is the only one that can measure, and the
only one that knows the facts in the header. A session that finds a stale figure
on another machine's page records it in `docs/backlog.md` instead. Each session
updates the pages it owns in the same commit as the change that moved a number
(AGENTS.md, "Keep the docs up to date"). The owners:

| page                                  | machine                                                                              |
| ------------------------------------- | ------------------------------------------------------------------------------------ |
| `rx7900xtx-radv.md`                   | the 9950X3D PC, Linux                                                                |
| `rx7900xtx-amdwin.md`                 | the 9950X3D PC, Windows install                                                      |
| `raphael-radv-ddr5-6000-64gb.md`      | the 9950X3D PC, Linux                                                                |
| `raphael-amdwin-ddr5-6000-64gb.md`    | the 9950X3D PC, Windows install                                                      |
| `raphael-radv-ddr5-5600-32gb.md`      | `linux-9060xt-infr` (Ryzen 5 7600)                                                   |
| `raphael-amdwin-ddr5-5600-32gb.md`    | `windows-9060xt-infr` (Ryzen 5 7600); not yet created, the owning session creates it |
| `rx9060xt-radv.md`                    | `linux-9060xt-infr`                                                                  |
| `rx9060xt-amdwin.md`, `rdna4-amdwin/` | `windows-9060xt-infr`                                                                |
| `mx550.md`, `xe1-anv.md`              | `office-infr`                                                                        |

**File name.** `<gpu>-<driver>.md` (`rx7900xtx-radv.md`, `xe1-anv.md`) for a
discrete card or an integrated GPU that exists on one machine. The Raphael iGPU
(2 CUs, RDNA2) is the same silicon on several machines with different memory,
and memory sets its speed, so its name carries the memory:
`raphael-<driver>-<memory type>-<configured speed>-<total size>.md`
(`raphael-radv-ddr5-6000-64gb.md`). The speed is the configured one in MT/s, not
the sticks' rating. A hostname is appended only when two machines still collide
on the whole name: `raphael-<driver>-<memory>-<speed>-<size>-<hostname>.md`.

**Header block.** The title is `# <GPU> (<architecture>, <memory>) — <driver>`,
and a table of these rows follows, each filled in or written "not recorded":

| row                  | content                                                                               |
| -------------------- | ------------------------------------------------------------------------------------- |
| GPU and architecture | name, architecture, CU count                                                          |
| Device memory        | VRAM size, or for an iGPU the carve-out and the device-local heap size Vulkan reports |
| Host                 | CPU; memory type, configured speed, size and channel count                            |
| Driver               | name and version, with how it was read (`vulkaninfo`, `infr devices`)                 |
| OS                   | distribution and kernel, or Windows build                                             |
| Owner                | the machine, as in the table above                                                    |
| Last full sweep      | date and the `infr` sha, and the oracle (`llama-bench` build and flags)               |

A field the repo's own records do not state is "not recorded"; it is never
guessed. A figure measured before a field changed (a driver update, a memory
swap) names the value it was measured on in its own entry.

**Sections, in this order.**

1. **Summary table.** The latest full sweep against llama.cpp, one row per
   model, quant and shape, with `infr` t/s, `llama.cpp` t/s and the diff side by
   side. It has the shallow cells (`pp512`, `tg128`, `tg64@d4096`, `pp4@d4096`)
   and the deep ones (`@16k` and `@32k`, loads and whole turns), so both ends of
   the context range are on the page. A sweep is re-run every 3 to 5 stacked
   perf changes. A page with no sweep yet says so in one line here and has no
   table.
2. **What the table says.** Bullets that read the table: wins, losses, the
   outliers and what they are blamed on. It links the analysis docs rather than
   repeating them.
3. **Dated sweeps and A/Bs**, newest first, each its own `###` heading with the
   date in it. A change measured after the last sweep goes here, and moves into
   the summary table the next time a sweep is run.
4. **Earlier point measurements.** Figures recorded before the page had this
   shape, or copied from the backlog where they were first written; each names
   its metric, model, driver and date.

**How a measurement is recorded.** Every entry states:

- the date, the `infr` sha (or both shas of an A/B), and the oracle build;
- the exact command line, with `--config` and the env knobs set, and the model
  and quant;
- the rounds (`-r`), whether the arms were alternated (A, B, A, B) or ran in
  blocks, and the spread between rounds;
- the load: taken under `agent-lock perf`, or the CPU load read beside it;
- the raw `t/s` of both sides and the ratio, never the ratio alone.

An A/B of one lever follows the same rules, with the two values of the parameter
in place of the two tools.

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
