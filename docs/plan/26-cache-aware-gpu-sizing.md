# 26 — GPU work sized by the last-level cache

**Status:** planned 2026-12-02 (owner, 2026-12-02: size GPU workloads by cache
size, as the CPU side does). Queued after plan 25 S1. S1 (`device.llc_bytes`)
and S2 (cache-aware grouped decode) are done ("S1, as built" and "S2, as built"
below); S1's sweep knee is checked against the published 96 MiB on the RX 7900
XTX and swept on Intel Xe1 ANV (~29.3 MiB) and NVIDIA MX550 (~1.2–1.4 MiB),
leaving only the RX 9060 XT (32 MiB) owed (B-LLC-SWEEP-LEFT in the backlog).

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

**A cache-size figure per device,** `device.llc_bytes`, settled per device, in
order:

1. a tuning-table row (device and driver keyed, like every other row), holding a
   published or measured figure;
2. otherwise a measured value: a read-bandwidth sweep over growing buffer sizes,
   taking the size where bandwidth falls to the memory rate as the effective
   cache. It runs once and is kept with the other per-device results, so a later
   run does not pay for it;
3. always overridable through `INFR_TUNE`, like any tuning value.

As built (S1), a row or setting resolves at device open with every other
parameter, but the measurement is settled the first time something reads the
figure, not at open: until a decision reads it (S2), only `infr tune show` does,
so an open costs nothing for a figure no decision uses yet. The measured figure
is left out of the tuning hash, so the hash says whether two runs were set up
alike, not how a measurement came out.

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

| #   | Slice                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                        | Note                                                                              |
| --- | -------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- | --------------------------------------------------------------------------------- |
| S1  | `device.llc_bytes`: the table rows for the devices we know, the bandwidth-sweep fallback and where its result is kept, `infr tune show` and `infr devices` print it                                                                                                                                                                                                                                                                                                                                                                          | the sweep's knee checked against the published 96 MB; the 32 MB (9060 XT) is owed |
| S2  | Cache-aware grouped decode: `attn_split.decode_gqa_heads` gains `auto` (the default when S2 landed; later promoted to default `2` on 2026-12-05 with the four fixed-2 rows removed), which groups a layer only when its K/V (`kv_len · nkv · hd` at the element size) exceeds `llc_bytes`, and only for a group ratio that wins there (under RADV on the 9060 XT, Qwen3-8B's four query heads a KV head gain 25.5% at d32768 while Qwen3-1.7B's two lose 1.8% at the same K/V size, so size alone does not decide); fixed values still force | A/B on the XTX, the Raphael, the 9060 XT, the Xe1 and the MX550                   |
| S3  | The decode attention chunk sized from `llc_bytes`, where the depth profile shows it matters (the Xe1's replay gap at depth is not the chunk: both builds run one chunk plan there, B-DECODE-ATTN-REPLAY-DEPTH)                                                                                                                                                                                                                                                                                                                               |                                                                                   |
| S4  | Prefill: the flash tile and the prefill chunk's re-read of the K/V prefix, after plan 27 (the flash prefill at depth) lands                                                                                                                                                                                                                                                                                                                                                                                                                  | the flash rewrite changes what is worth sizing                                    |
| S5  | GEMM split-K and tile defaults for an unknown card from `llc_bytes`, beside the measured rows                                                                                                                                                                                                                                                                                                                                                                                                                                                | default only; existing rows win                                                   |
| S6  | MoE: batching routed tokens per expert so each expert's weights are read once a batch, sized by `llc_bytes`                                                                                                                                                                                                                                                                                                                                                                                                                                  | after the whole-token MoE decode profile (B184)                                   |

**S2 reads the figure at a quiet point.** `VulkanBackend::llc` may run the
sweep, and the sweep's segments and a forward's are added to one backend-wide
GPU-time counter that both the submit splitter and the sweep read as a
difference: a sweep inside a forward's window is charged to that forward and
skews the splitter's learned throughput, and a forward completing inside the
sweep's window is charged to the sweep and lowers the rate it measures. While a
sweep runs (up to about a second on an integrated GPU) every other reader
blocks. So S2 reads the figure after the open, or before or between forwards,
never with segments in flight: a forward that needs it settles it before
recording.

**The A/B model set** is not one family: Qwen3 (0.6B, 1.7B, 8B, 30B-A3B),
gemma-3 (1b, 4b) for a second shape, and Bonsai/ternary models for the ternary
path (`docs/perf/benchmarking.md`, "The model set"). The decisions here branch
on `nh/nkv`, `hd`, `n_embd`/`n_ff` and the quant, so a Qwen3-only A/B covers one
corner.

## S1, as built

- **The parameter.** `device.llc_bytes` (bytes, 0 = not known) is a tuning
  parameter like any other, so a setting (`INFR_TUNE`, config, command line)
  wins over a row. Its default, 0, stands for the measured figure. Read through
  `VulkanBackend::llc`, which settles it once per backend: the setting or row,
  else the kept file, else a sweep run then (`llc::settle`). `infr tune show`
  reads it (`VulkanBackend::tuning_report_measured`), and so does S2's
  cache-aware decode ladder: a decode forward of a one-row attention graph
  settles it before recording (`settle_llc_for_decode` in `adapter/exec.rs`), so
  the first such decode forward may run the sweep. The tuning hash leaves the
  parameter out while it is at its default (`families::MEASURED`), so a
  measurement's noise never moves the banner's hash.
- **The rows.** Device rows keyed by vendor, driver, PCI id and compute-unit
  count, under both the AMD Windows driver and RADV: the RX 7900 XTX at 96 MiB
  (`amd-proprietary-rx7900xtx-llc`, `radv-rx7900xtx-llc`) and the RX 9060 XT at
  32 MiB (`amd-proprietary-rx9060xt-llc`, `radv-rx9060xt-llc`), from AMD's
  product pages (read 2026-12-02, cited in each row). The CU count keeps them
  off the RX 7900 XT and RX 9060, which share the PCI ids with smaller caches.
  No other row: the Raphael iGPU, the Intel Xe1 and the MX550 take the sweep.
- **The sweep** (`crates/infr-vulkan/src/llc/sweep.rs`). `bw_check.comp`'s
  `-DSWEEP` build (`bw_sweep`) reads a buffer a given number of passes in one
  dispatch, each pass starting one workgroup further in so no compute unit finds
  its own words in its private cache. Sizes run from 64 KiB to 1 GiB, capped by
  fixed limits (a fifth of the largest device-local heap,
  `maxStorageBufferRange`, `maxMemoryAllocationSize`) and by a quarter of the
  device memory free to the process (after `kernels.vulkan.max_vram`), which
  moves with load (leaving 20% idle headroom on `<= 4 GiB` discrete GPUs so
  `live` clears `fixed` and caches to disk); four to a doubling; each is read
  once to warm, then three times for at least 256 MiB each, timed by the segment
  timestamps on a queue family that writes them, the fastest counting; a queue
  without timestamps falls back to the wall time from before recording through
  the submit and wait, which includes the recording and the submit's fixed cost
  and so reads the small sizes low. Its buffers are plain device buffers, not
  activations, so they leave the activation high-water mark alone, and a buffer
  that is not in device-local memory refuses the sweep (0 for that process). The
  knee (`llc::sweep::knee`) takes the memory rate as the median of the top
  octave, the last size reading at least 1.5 times that as the end of the last
  cache level, that level's rate as the best within two octaves below it (so a
  faster L2 under an Infinity Cache does not count), and the effective size as
  where the rate crosses halfway between the two, interpolated on log size.
- **Where it is kept.** Beside the pipeline cache, in the infr cache directory:
  `vk-llc-<vendor>-<device>-<name-hash>.bin` (the name hash keeps two cards that
  share a PCI id, the RX 7900 XT and XTX at 0x744c, in separate files), sealed
  with the shared `kernel_cache` envelope, keyed by driver version and device
  name, payload the figure. A figure is kept only from a sweep that found a
  positive knee and read up to the fixed limits (`Sweep::to_keep`): one the free
  memory cut short could have stopped short of the memory plateau, and either
  that or a sweep with no knee would otherwise stand until the next driver
  version. Such a sweep's figure holds for its process only, and the next
  process to read the figure measures again. Once kept, a figure stands until a
  new driver version or until the file is deleted. The pipeline cache's switch,
  `kernels.vulkan.pipeline_cache_disk`, turns it off too.
- **Where it shows.** `infr tune show` (and `--json`) prints the settled figure
  and its source. `infr devices` prints it without opening the device: the
  listing reads the facts a row can match on from the physical device
  (`listing_facts`) and resolves the tuning with them, then takes a setting, a
  row or the kept file, else prints `not measured yet`.

Measured with the rows bypassed (`llc::tests::llc_sweep`, release, 2026-12-02,
nothing else on the GPU, AMD Windows driver):

| Device       | Knee, each run                         | Published | Cache rate     | Memory rate  | Sweep time  |
| ------------ | -------------------------------------- | --------- | -------------- | ------------ | ----------- |
| RX 7900 XTX  | 99.90, 99.46, 99.84, 98.67, 100.50 MiB | 96 MiB    | 3326–3359 GB/s | 839–851 GB/s | 0.08–0.47 s |
| Raphael iGPU | 0.41, 0.40, 0.33, 0.38, 0.40, 0.40 MiB | not known | 192–193 GB/s   | 63 GB/s      | 0.93–0.97 s |

The first XTX run (0.47 s) built the sweep's pipeline; the later ones took 0.08
to 0.10 s. On the XTX the curve shows both levels: about 5,700 to 6,000 GB/s up
to 6.7 MiB (the L2), about 3,300 GB/s from 9.5 to 90.5 MiB, 1,162 GB/s at 107.6
MiB and 840 GB/s from 128 MiB on. The knee lands 3% to 5% above the published 96
MiB, within one step of the sweep. On the Raphael the rate is about 190 GB/s up
to 0.25 MiB, falls through 134 to 125 GB/s by 0.5 MiB, holds about 85 to 90 GB/s
from 0.7 to 1.4 MiB (1.4 times memory, under the 1.5 a cache level needs) and 63
GB/s from 2.8 MiB on; the knee is the first drop, and moves within that shallow
step from run to run.

## S2, as built

- **The parameter.** `attn_split.decode_gqa_heads` is now a **ladder** value
  (`auto`, a fixed 1/2/4, or `value@threshold;…`) on the generic mechanism in
  `crates/infr-vulkan/src/tuning/ladder.rs` (`Schedule`, `Ty::Schedule`). It is
  a string parameter, so a row, the tuning file, config, `INFR_TUNE` and `--set`
  carry it; it parses to one canonical spelling and the tuning hash covers that
  spelling. `docs/kernel-tuning.md` ("Ladder values") and plan 10 §3.7 document
  the mechanism; `attn_nc_fa.gqa_heads` is the named next adopter.
- **The rule.** `auto` is the built-in ladder `1@0;2@1;4@4` over the layer's K
  and V bytes together (`kv_len · nkv · hd · element size · 2`; 2 bytes f16, 1 a
  Q8 cache) against `device.llc_bytes`: 1 while the K/V fits the cache, 2 from
  one cache's worth, 4 from `DECODE_GQA_G4_AT_LLC` (4) caches. The chosen step
  is narrowed by `attn_gqa_heads`, so a 2:1 head ratio caps at 2 and only hd 128
  without a window (where the `_g2`/`_g4` builds exist) groups at all. An
  unknown figure (`device.llc_bytes` 0) keeps 1; a fixed value forces at every
  depth and with no figure. (On 2026-12-05 `attn_split.decode_gqa_heads` was
  promoted to default `2` across all devices and the four fixed-2 rows for AMD
  Windows RDNA3/RDNA2, Intel Xe1, and MX550 were removed; an explicit `auto` or
  custom ladder at a user level or table row still selects the cache-aware
  ladder.)
- **Record-time decision.** The static path evaluates the ladder from the live
  `kv_len` each time it records. A record-once decode tape stores every group
  decision it made (`Recorder::take_gqa_decisions`, `DecodeReplay::gqa`), and
  `execute`/`execute_chain` re-evaluate them at the live depth: when a layer has
  moved into another band the tape is dropped and recorded again at the new
  position (a chain declines instead, and the caller's per-token execute
  re-records). So the decision follows the live count, not a figure frozen when
  the tape was built. In `infr bench` the first tape is recorded at a warmup
  position (`kv_len` 8) with one head and is re-recorded at the target depth.
- **The quiet point.** `execute` and `execute_chain` settle `device.llc_bytes`
  (`settle_llc_for_decode`) before any recording when a one-row attention will
  read it and the value is not fixed, so the sweep never runs with a segment in
  flight; the recorder then reads the settled figure.
- **Accuracy.** The grouped builds are bit-identical to one head
  (`attn_decode_gqa_heads_are_bit_identical`); the staircase only picks a build
  and a grid, never the arithmetic.
- **Measured** (release, 2026-12-02, AMD Windows driver, under
  `agent-lock perf`,
  `infr --config <empty file> bench --dev Vulkan0 MODEL -p 0 -n 64 -d D -r 3`,
  f16 KV, the llama-bench workload; values forced with
  `INFR_TUNE=attn_split.decode_gqa_heads=…`, `auto` explicit):

  | Device      | Model      | Depth | auto      | G=1       | G=2       | G=4        |
  | ----------- | ---------- | ----- | --------- | --------- | --------- | ---------- |
  | RX 7900 XTX | Qwen3-8B   | 0     | 116.4 t/s | 116.8 t/s | 115.8 t/s | 114.6 t/s  |
  | RX 7900 XTX | Qwen3-8B   | 32768 | 58.4 t/s  | 47.3 t/s  | 58.9 t/s  | 58.3 t/s   |
  | RX 7900 XTX | Qwen3-1.7B | 0     | 383.8 t/s | 382.1 t/s | 379.6 t/s | 2 by clamp |
  | RX 7900 XTX | Qwen3-1.7B | 32768 | 141.2 t/s | 141.1 t/s | 141.2 t/s | 2 by clamp |
  | Raphael     | Qwen3-1.7B | 0     | 19.5 t/s  | 19.5 t/s  | 19.5 t/s  | 2 by clamp |
  | Raphael     | Qwen3-8B   | 0     | 3.2 t/s   | 3.4 t/s   | 3.2 t/s   | 2 by clamp |

  Qwen3-8B at depth 32768 has 134,221,824 B of K/V a layer against the XTX's
  100,663,296 B cache (1.33 caches' worth), so `auto` takes 2 and gains 23.5%
  over one head; G=4 is level with G=2 there. Qwen3-1.7B has the same K/V at
  depth and the measured cells are level. At depth 0 every cell fits the cache
  and `auto` takes 1, within the run-to-run spread of G=1. The Raphael's
  measured cache is 410,528 B, so its depth-0 cells stay at 1 as well; its 8B d0
  spread was 3.2–3.4 t/s between rounds.

- **Owed.** The Raphael iGPU at d32768, where one `-r 1` run did not finish
  inside 30 minutes (B-LLC-DECODE-GQA-CELLS; RX 9060 XT RADV ships `2@0;4@4`,
  and Intel Xe1 ANV and NVIDIA MX550 ship `1@0;2@1`). A device row's ladder is
  the way to refine a card whose own 2-vs-4 threshold differs from the
  built-in 4.

## Not in this plan

- CPU cache sizing: plan 21 and B-CPU-TUNING-TABLE.
- Memory placement and upload paths: plan 25.
