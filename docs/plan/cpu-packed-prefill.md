# Packed CPU prefill below AVX-512

**Status:** planned (2027-01-02).

**Goal:** CPU prefill on AVX2, AVX-VNNI and ARM machines uses packed weights
where that is faster, as it does on AVX-512 VNNI.

## What exists today

- `linear_packed` runs `Q4_K`, `Q5_K` and `Q6_K` from groups of eight packed
  rows, but `linear_packed_ok` (`crates/infr-cpu/src/exec/linear.rs`) asks for
  AVX-512 VNNI. Zen 2 and 3, recent Intel desktops and laptops, and every ARM
  CPU take one weight row per dot.
- On ARM, dense prefill also skips the multi-row `Q4_K` tiles of `a424f38bd`:
  `linear_prefill` sets `q4k_tiles` to false off x86, so only MoE experts reach
  them. Whether packing is still needed after those tiles cannot be answered
  before they are in use.
- llama.cpp packs `Q4_K` for AVX2 and several formats for NEON
  (`ggml/src/ggml-cpu/repack.cpp`).

[`perf/cpu.md`](../perf/cpu.md) has the kernels for one row per format,
[`cpu-prefill-blocking-left`](../backlog/cpu-prefill-blocking-left.md) the
blocking of those. Neither plans packing.

## Slices

1. **K0: measure.** `pp512` and `pp2048` for Qwen3-0.6B and Qwen3-1.7B `Q4_K_M`,
   `Q5_K_M` and `Q6_K` against llama.cpp on the i7-1355U (AVX2 with AVX-VNNI),
   and with the tier capped to plain AVX2. **Stop the x86 part here** where infr
   is within 5%.
2. **K1: use the NEON tiles** in dense prefill, with a switch, profiled and
   measured on an Apple Silicon Mac (the owner of issue 100 has one and the
   commands), prefill and decode before and after recorded in
   `docs/perf/cpu.md`. Without a Mac, CI shows only that the bits are the same.
3. **K2: packed `Q4_K` with AVX-VNNI** (i7-1355U), then plain AVX2, which has no
   `vpdpbusd` and may not gain.
4. **K3: `Q5_K` and `Q6_K`** (i7-1355U).
5. **K4: packed `Q4_K` with NEON `dotprod`** (a Mac), if K1 leaves a gap.

Decode stays on the unpacked rows: packing per call does not pay for one token,
and a stored packed copy doubles the memory. That would be a plan of its own.

## Accuracy

Integer sums are exact, so a packed kernel gives the same block sums as the
plain one. The float sum over blocks must keep its order, since the CPU is the
reference for the GPU tests: each kernel is compared bit for bit with the scalar
one.
