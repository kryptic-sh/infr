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

S1 runs first because its figures are S2's baseline. S2 is the slice that makes
the blocking reach most CPUs. S3 and S4 reuse S2's kernel shape. S5 to S7 close
the measurement gaps. When the last slice lands, B235 is deleted.
