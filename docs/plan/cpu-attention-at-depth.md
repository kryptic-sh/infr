# CPU attention at depth

**Status:** planned (2027-01-02).

**Goal:** CPU prefill and decode keep up with llama.cpp at 4k to 32k of context.

## Decided by the owner (2027-01-02)

- **The CPU's dots may change their order of summation (A5),** if the new order
  is at least as exact as today's. It lands with a look at every emulated order
  that uses these dots, and with new references.

## What exists today

`CpuBackend::attend_all` and `Attend::attend_group` in
`crates/infr-cpu/src/exec/attention.rs`:

- One query row at a time walks all K rows, then all V rows. Each query widens
  the f16 rows again.
- The f16 dots and axpys are 8 lanes wide, also on CPUs with AVX-512.
- KV rows are stored by position, then head, so one head's rows lie apart.
- llama.cpp tiles queries against keys for prefill
  (`ggml_compute_forward_flash_attn_ext_tiled`).

`docs/perf/cpu.md` has the gap on a Ryzen 5 7600 with Qwen3-0.6B `Q4_K_M`:
decode 0.75x at 4k and 0.67x at 16k, `pp512` at 4k 0.29x. They are older than
`b3c521c67`, which changed the task split. Prefill at 16k and 32k was never
measured.

## The task split of `b3c521c67`

It makes one task of all query heads that share a KV head, and splits such a
group only into parts of four heads or more. For one query row, gemma-3-1b (4
heads, one KV head) gets a single task and Qwen3-0.6B (16 and 8) eight, on any
number of threads. Before, each head was a task. An earlier branch with one task
per KV head (`rdna4-linux/b108-gqa-share`) lost about 18% of `tg64` at 4k on the
Ryzen 5 7600: 8 tasks over 6 threads instead of 16.

On the i7-1355U no loss shows. Decode of 32 tokens in t/s, `5aa099387` (before)
against `91554a7c8`, two runs each in ABBA order on 2027-01-02; other changes
lie between the two commits:

| Model             | Depth | Before       | After        |
| ----------------- | ----- | ------------ | ------------ |
| gemma-3-1b Q4_K_M | 0     | 14.35, 15.04 | 14.89, 15.37 |
| gemma-3-1b Q4_K_M | 4,096 | 13.98, 14.20 | 14.06, 14.19 |
| Qwen3-0.6B Q4_K_M | 0     | 44.45, 44.08 | 44.88, 44.30 |
| Qwen3-0.6B Q4_K_M | 4,096 | 13.96, 13.60 | 14.92, 14.62 |

## Slices

1. **A0: the same on CPUs with more bandwidth.** `tg64` at 0, 4k and 16k before
   and after `b3c521c67` itself, on the Ryzen 5 7600 and the Ryzen 9 9950X3D. If
   either loses, allow parts below four heads when there are fewer tasks than
   threads. The bits stay the same. The branch `rdna4-linux/b108-gqa-share` can
   go once the Ryzen 5 7600 has been measured.
2. **A1: measure the rest.** `pp512` and `tg64` with Qwen3-0.6B at 16k and 32k
   against llama.cpp, with cache and TLB misses, on the same two hosts, and
   Ternary-Bonsai-1.7B at 4k and 16k, not measured since the f16 dots and axpys.
   It decides the order of A2 to A6.
3. **A2: tiles over keys.** A block of query rows shares one tile of K, then one
   of V, each widened once. Every query still sees the keys in order, so the
   bits stay the same.
4. **A3: a register-blocked q·k tile,** several queries against several keys,
   keeping the order of `dot`. Not tried yet.
5. **A4: 16 lanes for the value rows on AVX-512.** `axpy` gives the same bits at
   any width, and it was 33.3% of a decode at depth in the profile of
   `docs/perf/cpu.md`.
6. **A5: 16 lanes for the dots.** This changes the order of the sums, and the
   CPU is the reference for every GPU test. The owner
   [allowed it](#decided-by-the-owner-2027-01-02) if it is at least as exact as
   today's order: show that against the f32 reference on every gate model first,
   then look at every emulated order that uses these dots, and make new
   references.
7. **A6: rows of one head stored together,** only if A1's TLB figures ask for
   it: it touches KV writes, rings and copies between slots.

A2, A3 and A6 are measured on the Ryzen 9 9950X3D and the i7-1355U, A4 and A5 on
the Ryzen 9 9950X3D and the Ryzen 5 7600, since the i7 has no AVX-512.

## Accuracy

A0 to A4 and A6 are bit-identical: compare the output at every thread count and
SIMD tier. A5 is the only one that is not.
