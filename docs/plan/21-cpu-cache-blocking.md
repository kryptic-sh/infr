# 21 — CPU prefill cache blocking on every CPU

Finish what the cache-sized prefill blocking (`crates/infr-cpu/src/prefill.rs`,
sized from `infr_plat::cache`) left open, so the blocking pays on every CPU, not
only on one with AVX-512 VNNI. The open items are `docs/backlog.md` § B235; this
plan orders them. The owner asked for all of it to be finished (2026-11-30).

## What holds today

- `infr_plat::cache` reads L1d, L2 and L3 with how many logical processors share
  each (Windows, Linux sysfs, macOS `sysctlbyname`, a CPUID fallback), and each
  compute thread's share of them sizes the prefill `Op::Linear` blocks: rows a
  task holds, tokens it runs over them at a time, and the span one pass takes.
- Only the packed AVX-512 VNNI GEMM (Q4_K, Q5_K, Q6_K) is blocked by default.
  The per-row kernels, which every route on a CPU without AVX-512 VNNI and every
  other format take, keep the fixed schedule: blocking them lost 2 to 5% on the
  Ryzen 9 9950X3D because they decode a weight row again on every call.
- Every blocking gives the same bits
  (`linear_prefill_is_bit_identical_under_every_blocking`); the blocking only
  changes speed.

## Rules for every slice

- Output bit-identical to today's on every route it touches, shown by the
  bit-identity test extended to that route and seen red against a planted
  reordering.
- A default turns on only where a measurement shows a gain and no loss:
  `infr --config <empty file> bench --dev cpu MODEL -p {512,2048} -n 0 -r 3`,
  builds alternated over at least three rounds under `agent-lock perf`, as in
  `docs/perf/cpu.md`.
- The machines and what each covers: the Ryzen 9 9950X3D (Windows, Zen 5,
  AVX-512 VNNI, large X3D L3), the Ryzen 5 7600 (Linux, Zen 4, AVX-512 VNNI, 32
  MB L3) and the Intel Raptor Lake-U laptop (Linux, no AVX-512, hybrid cores,
  low memory: one heavy job at a time).

## Slices

| #   | Slice                                                                                                                                                                                                       | Where                     | Verification                                                                     |
| --- | ----------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- | ------------------------- | -------------------------------------------------------------------------------- |
| S1  | Measure what exists on the two other CPUs: the detected caches and block sizes, and automatic against fixed blocking on Qwen3-1.7B Q4_K_M plus one per-row route                                            | the 7600, the laptop      | the detected caches against `lscpu -C`; three alternated rounds                  |
| S2  | Per-row kernels decode their weight rows once per task and keep them while token blocks pass, then blocking on for those routes where it gains                                                              | Windows, then both others | bit identity on every covered format; six alternated rounds; AVX2 forced as well |
| S3  | The MoE expert GEMMs (`moe.rs`, `expert_gemm_range`) take the same blocking                                                                                                                                 | Windows, 7600             | bit identity on the expert path; an MoE model measured                           |
| S4  | The innermost level sized to L1: split the reduction over super-blocks with per-token partial sums held across the split, in the same order, where a packed group no longer fits L1d (past about 4K inputs) | Windows, 7600             | bit identity; measured on `ffn_down`-shaped layers                               |
| S5  | The span level measured where the activations outgrow the last-level cache (a long prompt on the 7600's smaller L3), and its sizing corrected if it loses                                                   | the 7600                  | forced spans against no split at a prompt past the L3                            |
| S6  | The macOS cache arm run for real: `this_host_reports_its_caches` enabled on macOS, so the `macos-15` CI runner checks the `sysctlbyname` arm on Apple silicon                                               | CI                        | the test runs and passes on the macOS job                                        |
| S7  | Cache counters: `perf stat` L2 and L3 miss counts before and after on Linux, so the gain is shown as less cache traffic and not only as throughput                                                          | the 7600                  | miss counts in `docs/perf/cpu.md` beside the throughput                          |

## S1 results

**Ryzen 5 7600** (linux-9060xt-infr, 2026-11-30; Linux 6.18.9, release build of
`4d1ec6f5`, GPUs idle, no other job):

- Detection (sysfs, `source: Os`) matched `lscpu -C`: L1d 32 KiB and L2 1 MiB
  per core, each shared by two logical CPUs; one 32 MiB L3 shared by all 12. The
  pool ran 12 threads (SMT on), so each thread's share is
  `ThreadShare { l2: 524288, llc: 33554432 }`.
- Blocks on Qwen3-1.7B Q4_K_M at pp2048, read from a throwaway probe: the
  2048→6144 gate/up (packed Q4_K) took 5 units of 44 tokens, and the 6144→2048
  Q6_K down 1 unit of 12 tokens. The span never split: the prompt runs as
  1024-row chunks (the ubatch), and a chunk's activations (about 2.8 MB) fit the
  L3.
- `bench --dev cpu -p {512,2048} -n 0 -r 3`, automatic (A) against the fixed
  schedule (B: `prefill_rows = 8`, tokens and span unbounded), 3 rounds with the
  order flipped, CPU busy 95–96% with the bench's own threads:

  | Model                | Route       | pp512 A | pp512 B | pp2048 A | pp2048 B |
  | -------------------- | ----------- | ------- | ------- | -------- | -------- |
  | Qwen3-1.7B Q4_K_M    | packed GEMM | 446.0   | 445.3   | 258.2    | 254.2    |
  | gemma-3-1b-it Q4_K_M | per-row     | 213.7   | 212.8   | 201.6    | 201.5    |

  So the packed route gains about 1.6% at pp2048, as on the 9950X3D, and the
  per-row route is unchanged (it keeps the fixed schedule).

Found on the way:

- **No log names the cache levels or the chosen blocks.** Only
  `RUST_LOG=infr_cpu=debug` prints the thread share. Printing each route's
  `Blocks` at debug level would make every later measurement checkable without a
  probe build; it belongs with S2.
- **The span only matters above the ubatch.** Prefill runs in ubatch-sized
  chunks, so a span sized to the L3 splits only when a chunk's activations
  outgrow it. S5 has to raise the ubatch, or use a model with wider activations,
  to measure it at all.

**Intel Core i7-1355U** (Raptor Lake-U, 2 P-cores with SMT and 8 E-cores, 12
logical; office-infr, 2026-11-30, Arch Linux, release build of `485f7bce`, under
`agent-lock perf`): AVX2 and AVX-VNNI, no AVX-512, so every route is per-row.

- Detection (sysfs) is right for the hybrid part, where `lscpu -C` is not (it
  reports only the P-core sizes): L1d 48 KiB per P-core pair and 32 KiB per
  E-core, L2 1280 KiB per P-core pair and 2048 KiB per cluster of four E-cores,
  one 12 MiB L3. With 12 workers `Caches::share` takes the smallest share, an
  E-core's 512 KiB of L2, so `ThreadShare { l2: 524288, llc: 12582912 }`.
- On the per-row route the automatic sizes are the fixed schedule, so the shares
  change nothing there yet. Forcing `prefill_rows = 16`, `prefill_tokens = 32`
  against automatic, Qwen3-1.7B Q4_K_M, 3 rounds with the order flipped: pp512
  46.77 against 48.03 t/s (−2.6%, lower in every round), pp2048 36.07 against
  35.83 (within noise). The same shape as the 9950X3D's per-row token blocking,
  on a 12 MiB L3: S2's baseline here is 48.0 and 35.8 t/s.

S1 runs first because its figures are S2's baseline. S2 is the slice that makes
the blocking reach most CPUs. S3 and S4 reuse S2's kernel shape. S5 to S7 close
the measurement gaps. When the last slice lands, B235 is deleted.

## S6 status

**Done 2026-11-30.** The `macos-15` leg passed at `51b56aee` (run 46355270242)
and printed
`Caches { l1d: [Instance { bytes: 131072, logical: 1 }], l2: [Instance { bytes: 12582912, logical: 3 }], l3: [], logical: 3, source: Os }`
with `hw.perflevel0.cpusperl2 Some(3), hw.logicalcpu Some(3)`: a one-level
Apple-silicon guest that reports its L2 shared by exactly its own processors, so
the clamp in `sort` does not fire there. The `sysctlbyname` reading is now
`sysctl` in `crates/infr-plat/src/cache.rs`, fed a value lookup, so
`macos_sysctl_values_read` checks it on every platform: against values recorded
on an M1 Mac mini (two performance levels), and against synthetic ones for a
level with an L3, a guest reporting a cluster wider than itself, and an Intel
Mac (`hw.cacheconfig`, with a level reported as zero bytes). It was seen red
against a misspelt `sysctl` name, a wrong or swapped `hw.cacheconfig` index, a
dropped zero-size filter and an optional `hw.logicalcpu`.
`this_host_reports_its_caches` now runs on macOS too, where the `test` matrix's
`macos-15` leg runs the workspace's nextest suite: it asserts an OS answer with
plausible sizes, sharing that widens level by level (`sort` holds it to the
processors there are; the test does not assert that), and on Apple silicon one
L1d and one L2 per performance level, matching `hw.perflevelN.l1dcachesize`. S6
is done when that leg passes; record the line it prints
(`hw.perflevel0.cpusperl2` against `hw.logicalcpu`, shown on success by
`.config/nextest.toml`) beside the pass, to settle whether the guest reports a
cluster wider than itself.

Found on the way, and fixed with it: a VM guest can report its host's cluster,
wider than the guest, so the reader now holds every instance's sharing to the
processors there are; and `Caches::share` counted every processor on an instance
as a user even when fewer workers were allowed there (two workers on a 16-way L3
each got a sixteenth), so it now counts at most the workers.
