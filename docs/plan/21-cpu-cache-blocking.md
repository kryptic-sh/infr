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
- By default the packed AVX-512 VNNI GEMM (Q4_K, Q5_K, Q6_K) is blocked, and so
  are the decode-once per-row kernels (on x86-64, Q6_K and Q5_0 at AVX2 and up,
  and Q8_0 and Q4_K below AVX-512; S2). The other per-row kernels keep the fixed
  schedule: blocking them lost 2 to 5% on the Ryzen 9 9950X3D because they
  decode a weight row again on every call.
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
| S4b | The packed GEMM's token tile a setting (`kernels.cpu.packed_tile`: 4, 6 or 8), with a default wider than four where it gains                                                                                | Windows, 7600             | bit identity at every width; six alternated rounds                               |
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

## S2 results

**Ryzen 9 9950X3D** (Windows 11, 2026-11-30): done. Q6_K and Q5_0 at AVX2 and
up, and Q4_K below AVX-512, decode their rows once per task and span
(`kernels/rows.rs`, `prefill::for_decoded_rows_mut`), eight rows a task, with
the automatic token blocks and spans. Bit-identical:
`split_kernels_match_the_scalar_kernel_under_every_token_blocking` (every tier,
against the scalar kernel) and
`linear_prefill_is_bit_identical_under_every_blocking` (with a check of which
route ran). The kernel test was seen red against two planted reorderings: the
Q6_K VNNI dot's odd-token tail summed in reverse, and two adds of the AVX-512
Q8_0 dot swapped. The Linear test was seen red against the first, which its
token blocks reach differently from its one-call reference, and stays green on
the second, which changes the reference the same way; disabling the route turned
its route check red. Six alternated rounds against `main`: gemma-3-1b-it Q4_K_M
+8.6% / +13.8% (pp512 / pp2048), Llama-3.2-1B-Instruct Q8_0 +0.9% / +3.5% on the
decode-once route at AVX-512, and with `INFR_CPU_MAX_TIER=avx2` +7.7% / +11.3%
and +3.9% / +6.5%; the table and the two schedules that lost are in
`perf/cpu.md`. `RUST_LOG=infr_cpu=debug` now logs each route's chosen blocks
(`cpu prefill blocks: …`), once per route, format and weight shape.

**Ryzen 5 7600** (Linux, 12 threads, 2026-11-30; `main` `f9048cc8` against
`a9af7c58`, six rounds flipped): gemma-3-1b-it +7.4% / +7.3% (6 of 6 rounds),
Qwen3-1.7B (packed) unchanged, and Llama-3.2-1B Q8_0 on the decode-once route at
AVX-512 −2.8% / −1.9% (0 of 6 rounds above `main`, ranges disjoint). By the rule
above, **Q8_0 at AVX-512 keeps the batch kernel's fixed schedule**
(`q8_0_decodes_once` in `crates/infr-cpu/src/lib.rs`,
`linear_prefill_is_bit_identical_under_every_blocking` checks the route and was
seen red with the route re-enabled), so Llama there runs `main`'s kernels and
schedule, with the same bits, through the refactored `Q8_0Rows::batch` (which
adds the activation length checks); Q6_K and Q5_0 keep the route. Figures in
`perf/cpu.md`.

**Intel i7-1355U** (Raptor Lake-U, AVX2 and AVX-VNNI, no AVX-512, Arch Linux,
2026-11-30; `main` `5d976bac` against `6f5547ae`, six rounds alternated under
`agent-lock perf`): Qwen3-1.7B Q4_K_M +2.1% / +4.0% (every route per-row there),
gemma-3-1b-it +6.8% / +8.7%, and Llama-3.2-1B Q8_0 on the decode-once route at
AVX2 −0.65% / +4.9% over the five rounds without desktop interference (B lower
at pp512 in all five). A loss at pp512 again, so by the rule above Q8_0 first
kept the fixed schedule at every tier. **The owner then accepted the AVX2
trade** (2026-11-30): the small loss is on short prompts, and deep prefill,
where it gains, is where speed matters more. So **Q8_0 takes the route below
AVX-512 and keeps the fixed schedule at AVX-512**, where the 7600 lost at both
sizes (`q8_0_decodes_once`; the route check runs at the host tier and at AVX2
and was seen red with the gate forced on and forced off). Figures in
`perf/cpu.md`.

**S2 is done:** the decode-once route is the default for Q6_K and Q5_0 at AVX2
and up and for Q8_0 and Q4_K below AVX-512; Q8_0 at AVX-512 is declined for now
(`backlog.md` § B236). The formats S2 did not cover are in `backlog.md` § B235.

S1 runs first because its figures are S2's baseline. S2 is the slice that makes
the blocking reach most CPUs. S3 and S4 reuse S2's kernel shape. S5 to S7 close
the measurement gaps. When the last slice lands, B235 is deleted.

## S3 status

**Done 2026-11-30** on the Ryzen 9 9950X3D, **both parts off by default**;
figures in `perf/cpu.md`, "MoE expert GEMMs: blocking and task order".

- **The blocking** (`kernels.cpu.moe_blocking`): the expert GEMMs take the
  prefill blocking per bucket of routed tokens (`moe::stage_blocking`,
  `moe::expert_route`), on the packed GEMM, the cached Q4_K pack and the
  decode-once kernels, with no span level. Bit-identical:
  `moe::tests::expert_gemm_range_is_bit_identical_under_every_blocking` (every
  x86-64 tier, every route that holds rows, with a route check),
  `moe_prefill_is_bit_identical_under_every_blocking` (the whole op, host tier
  and AVX2, with a route check and the switch off) and `moe_batch_identity`'s
  forced-blocking batch, seen red against a token-block offset on the cached
  pack, a doubled sparse add, a skipped first token on the decode-once rows, and
  the blocked branch disabled (route checks red). Six rounds on Qwen3-30B-A3B
  and ERNIE-4.5-21B-A3B Q4_K_M (three with AVX2 forced): up to +3.5% on
  `infr bench`'s prompt with AVX2 forced, but within ±1% on real text at both
  tiers, so it is off. A task holds up to its own rows
  (`Tiling::blocks_for_task`), with no balance cap.
- **Largest bucket first** (`kernels.cpu.moe_largest_first`): the task list in
  descending bucket size. It lost about 3% on real text on both models at the
  default tier, against at most +1.2% on the bench prompt, so it is off.
- **On the Ryzen 5 7600** (2026-12-01, three alternated rounds per tier, the old
  bench prompt, real text and a short real text): the blocking loses at the
  default tier on ERNIE (−3.2% at pp2048, every round) and is level on Qwen3
  once a cold first round is set aside. With AVX2 forced it was above off in 22
  of 24 rounds, with real text +0.9% and +2.4%. **Open:** a per-tier default (on
  at AVX2) once a six-round repeat on real text and the new bench prompt
  confirms it. One largest-first pair settled nothing.
- **Found on the way:** `infr bench`'s prompt then (ids 0 to 99, repeating)
  routed MoE models pathologically (one expert took nearly every token), so MoE
  work was measured on real text too, and every "bench prompt" figure above is
  that old prompt's. `infr bench` now feeds seeded random ids across the
  vocabulary: random ids, as `llama-bench` feeds (it draws `rand() % n_vocab`).
  Not measured: the 7600 and the laptop, whose smaller L3 is where the blocking
  might pay.

## S4 and S4b status

**S4 is closed on the Ryzen 9 9950X3D and the Ryzen 5 7600: there is no L1
ceiling.** `repack::bench::packed_gemm_time_by_reduction_length` (one thread,
one packed 8-row group, 96 tokens) shows no rise in time per super-block per
token as the group grows past L1d, to 303 KiB on the 9950X3D and 145 KiB on the
7600 (the earlier bench's largest `nb`); on the 7600 also with the SMT sibling
busy, where the time doubles flat in `nb` (the shared VNNI and load ports, not
L1). Splitting the reduction has nothing to win back. Tables in `perf/cpu.md`,
"Packed GEMM token tiles".

**S4b, done 2026-11-30 on the 9950X3D:** the packed GEMM's token tile is
`kernels.cpu.packed_tile` (4, 6 or 8), default eight, on the dense Linear, the
MoE expert GEMMs and the router, with a call's remainder as one narrower pass
and the automatic token blocks whole numbers of the tile. Bit-identical at every
width (`repack::bench::every_tile_width_gives_the_single_token_bits`,
`linear_prefill_is_bit_identical_under_every_blocking`,
`moe::tests::expert_gemm_range_is_bit_identical_under_every_blocking`,
`moe_prefill_is_bit_identical_under_every_blocking`), seen red against a planted
token swap in the eight-token Q4_K tile and a planted skipped remainder token on
the Q6_K path. Six rounds against four: eight gained +2.5 to +4.8% at pp2048 and
+2.3 to +7.6% at pp512 on Qwen3-1.7B, SmolLM3-3B and Qwen3-8B, and +0.2 to +2.8%
on real text, Qwen3-30B-A3B included. **On the 7600** (2026-12-01, six rotated
rounds, Qwen3-1.7B Q4_K_M and Q6_K), six is never behind eight. It is level at
pp512/pp2048, within about 1%, and ahead on real text by 3.5% (Q6_K, every
round) and 2.3% (Q4_K_M, one round a near tie). **On the 9950X3D with Q6_K
files** (2026-12-01, six rotated rounds, Qwen3-1.7B and Qwen3-8B Q6_K), eight is
ahead of six in every cell, by 0.5 to 2.7%, so a per-format default (six for
Q6_K) would lose on Zen 5; the default stays eight. **Open:** a per-CPU choice
of six for Q6_K on Zen 4, and whether Q4_K follows there (its microbench
preferred eight).

## S5 and S7 status

**Done 2026-11-30** on the Ryzen 5 7600; figures in `perf/cpu.md`, "The span at
long prompts, and cache counters".

- **S5:** the automatic span (on Qwen3-1.7B 5852 tokens on the 2048-input
  projections and 1956 on `ffn_down`: half the 32 MiB L3 over each route's
  activation bytes a token) against no split and a forced 4096, with the ubatch
  raised to the prompt so the span splits. At pp8192 (three rotated rounds; only
  `ffn_down`'s unsplit activations outgrow the L3 there) all three are within 1%
  (auto 43.4, no split 43.1, span 4096 43.0 t/s), inside the spread; at pp16384
  (one round, 44 minutes a run, where every route's activations outgrow it) all
  three ran 18.5 t/s. The Linears are at most about 17% and 7% of those runs,
  attention the rest, so the span has no end-to-end effect at these depths and
  its sizing is unchanged; a few percent inside the Linears is below what the
  runs resolve.
- **S7:** `perf stat` over automatic against fixed blocking at pp2048, where the
  span does not split, so it measures the row groups and token blocks: +2.4%
  throughput, with about 6% fewer L2 demand misses, 9% fewer L2 prefetches
  served from the L3, 3% fewer cycles, and DRAM fills within about 4%. The
  counters cover the whole process (load and warm-up diluting the ratios), and
  L3 misses are read from the core side, since the `amd_l3` uncore PMU is not
  loaded on that host.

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
