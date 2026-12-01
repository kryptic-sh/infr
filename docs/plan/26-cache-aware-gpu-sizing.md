# 26 — GPU work sized by the last-level cache

**Status:** planned 2026-12-02 (owner, 2026-12-02: size GPU workloads by cache
size, as the CPU side does). Queued after plan 25 S1.

## Why

The grouped decode attention (`attn_split.decode_gqa_heads`, landed 2026-12-01)
pays off only once a layer's K/V no longer fits the GPU's last-level cache:
below that, each query head's repeat read of its KV head's rows is served from
cache and nearly free, and grouping costs a little. Measured with a fixed row of
2 or 4 heads a workgroup, all with the default `llama-bench` workload:

| Device (driver)                 | Last-level cache | Shallow cost              | Gain at depth                |
| ------------------------------- | ---------------- | ------------------------- | ---------------------------- |
| RX 7900 XTX (AMD Windows)       | 96 MB            | −0.8% Qwen3-8B d0         | +24.3% Qwen3-8B d32768       |
| RX 9060 XT (RADV), round 1 of 3 | 32 MB            | −2% to −4% Qwen3-8B d8192 | +25% to +29% Qwen3-8B d32768 |
| Intel Xe1 (ANV), Qwen3-0.6B     | not known here   | −2.7% d0, −1.7% d4096     | +11% d16384, +43% d32768     |
| NVIDIA MX550, Qwen3-0.6B        | not known here   | −1.1% d0                  | +3.5% d4096 (its deepest)    |

The 96 MB and 32 MB are the cards' published Infinity Cache sizes. The earlier
attempt at grouping was declined on a model whose K/V fit the XTX's cache (B7),
which is the same effect from the other side. A rule that groups only where a
layer's K/V outgrows the cache keeps every depth gain and drops every shallow
cost. Other GPU choices have the same shape: the decode attention chunk, the
prefill flash tile and how often a chunk re-reads the K/V prefix, the GEMM
split-K and tile picks, and how MoE expert work is batched.

The CPU already sizes its work this way: plan 21's prefill cache blocking reads
the CPU's cache sizes, with per-CPU tuning rows over it (B235,
B-CPU-TUNING-TABLE). Vulkan reports no cache size, so the GPU needs its own
source.

## Design

**A cache-size figure per device,** `device.llc_bytes`, resolved once at device
open, in order:

1. a tuning-table row (device and driver keyed, like every other row), holding a
   published or measured figure;
2. otherwise a measured value: a read-bandwidth sweep over growing buffer sizes,
   taking the size where bandwidth falls to the memory rate as the effective
   cache. It runs once and is kept with the other per-device results, so a later
   run does not pay for it;
3. always overridable through `INFR_TUNE`, like any tuning value.

A GPU cache is shared by every compute unit and by whatever else runs, so a
"fits in cache" test is a threshold, not a guarantee: each decision that reads
`llc_bytes` keeps its own tuning parameter, and a fixed value still forces the
old behaviour.

**Decisions move over one at a time,** each with an A/B at both ends of depth on
the devices we have and output kept bit-identical (these choices change which
build runs, not the arithmetic of a head, a tile or a sum, unless a slice says
otherwise and runs the tolerance gate).

**A shared card, and several cards (owner, 2026-12-02).** One card can run
several models at once (`infr multi`, and plan 18's model manager with
`serve.max_resident`), or several sessions of one model, and their working sets
share the one last-level cache. Several cards can also serve the same models and
endpoints (tensor and expert parallel, and `infr multi` placing models across
devices), each with its own cache. So:

- The figure a decision compares against is the cache share this work can
  expect, not the whole cache: `llc_bytes` divided among the streams active on
  that device. The process knows its own resident models and live sessions per
  device; other processes on the card are not visible and stay a documented
  limit, covered by the tuning override.
- Decisions follow the live count, not a figure frozen at load: a second model
  arriving or leaving moves them, at the next point a plan is built (a recorded
  replay plan is re-recorded when the count it was sized for changes). A choice
  that depends on the count must not change output bits: it picks a build, never
  the arithmetic.
- Throughput, not only single-stream latency, is what a shared card is judged
  on. Each slice measures both: one stream alone, and two concurrent streams on
  one card (two models, and two sessions of one model) reporting each stream's
  rate and the sum.
- Every device resolves its own `llc_bytes`. A tensor- or expert-parallel model
  sizes each rank's work against that rank's device, and a mixed set of cards
  (the XTX and the Raphael iGPU here) must not apply one card's figure to the
  other. The multi-GPU tests run under each slice that touches a dispatch they
  use.

## Slices, in order

| #   | Slice                                                                                                                                                                                                                                                                                                                                                                                                                                         | Note                                                            |
| --- | --------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- | --------------------------------------------------------------- |
| S1  | `device.llc_bytes`: the table rows for the devices we know, the bandwidth-sweep fallback and where its result is kept, `infr tune show` and `infr devices` print it                                                                                                                                                                                                                                                                           | the sweep's knee checked against the published 96 MB and 32 MB  |
| S2  | Cache-aware grouped decode: `attn_split.decode_gqa_heads` gains `auto` (the default), which groups a layer only when its K/V (`kv_len · nkv · hd` at the element size) exceeds `llc_bytes`, and only for a group ratio that wins there (under RADV on the 9060 XT, Qwen3-8B's four query heads a KV head gain 25.5% at d32768 while Qwen3-1.7B's two lose 1.8% at the same K/V size, so size alone does not decide); fixed values still force | A/B on the XTX, the Raphael, the 9060 XT, the Xe1 and the MX550 |
| S3  | The decode attention chunk sized from `llc_bytes`, where the depth profile shows it matters (the Xe1's replay gap at depth is not the chunk: both builds run one chunk plan there, B-DECODE-ATTN-REPLAY-DEPTH)                                                                                                                                                                                                                                |                                                                 |
| S4  | Prefill: the flash tile and the prefill chunk's re-read of the K/V prefix, after plan-flash slice B lands                                                                                                                                                                                                                                                                                                                                     | the flash rewrite changes what is worth sizing                  |
| S5  | GEMM split-K and tile defaults for an unknown card from `llc_bytes`, beside the measured rows                                                                                                                                                                                                                                                                                                                                                 | default only; existing rows win                                 |
| S6  | MoE: batching routed tokens per expert so each expert's weights are read once a batch, sized by `llc_bytes`                                                                                                                                                                                                                                                                                                                                   | after the whole-token MoE decode profile (B184)                 |

## Not in this plan

- CPU cache sizing: plan 21 and B-CPU-TUNING-TABLE.
- Memory placement and upload paths: plan 25.
