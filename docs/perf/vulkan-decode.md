# Vulkan decode against llama.cpp (2026-12-01)

The decode half of the depth work: grouped decode attention, and the cache-aware
ladder that decides when to group. Measurement only, except "Decode attention
with GQA groups", which records the kernel change it landed. The prefill half —
depth prefill against llama.cpp, the flash prefill's limits and the three fixes
of 2026-12-03 — is [`vulkan-long-context.md`](vulkan-long-context.md); the
numbers per device are in [`devices/`](devices/).

## Decode attention with GQA groups (2026-12-01)

`attn_decode.comp` ran one workgroup per query head and chunk, so each query
head of a KV group loaded that group's K and V rows again: four loads of every
row on Qwen3-8B (32 query heads over 8 KV heads), two on Qwen3-1.7B (16 over 8).
The tuning parameter `attn_split.decode_gqa_heads`
([`kernel-tuning/attention.md`](../kernel-tuning/attention.md)) has one
workgroup take 2 or 4 heads of a KV head, loading each row once for all of them,
with each head's arithmetic unchanged, so the output was bit-identical where it
was tested. The test `attn_decode_gqa_heads_are_bit_identical`, which the
sections below record, has since been replaced by
`attn_decode_builds_match_their_emulation`, which holds every build to the CPU
reference. llama.cpp's Vulkan flash attention does the same at decode: it makes
the query rows of a workgroup the `gqa_ratio` heads of one KV head
(`ggml_vk_flash_attn`, `flash_attn_decode_phase_1.comp`).

The earlier attempt at grouping
([`decode-at-depth-workgroup-width`](../backlog/decode-at-depth-workgroup-width.md))
measured 1.87 times slower on the RX 7900 XTX with Qwen3-30B-A3B. That model's
K/V is 67 MB a layer at d32768 and fits the card's 96 MB Infinity Cache, so the
repeated loads were nearly free. Qwen3-8B's is 134 MB a layer, past the cache,
and there the repeated loads reach memory.

### RX 7900 XTX

- **Setup.** AMD Windows driver; infr release at `a105c29b` (base) against this
  change's build with `INFR_TUNE=attn_split.decode_gqa_heads=G`; Q6_K models
  from the HF cache; f16 KV; the default llama-bench workload;
  `infr --config <empty file> bench --dev Vulkan0 MODEL -p 0 -n 64 -d D -r 3`.
  Three rounds, the legs alternated within each round, under `agent-lock perf`;
  another session's builds ran between the measurements, none during them.
- **Cells.** The mean of the three rounds' 3-rep means, in t/s.

| Model      | Depth | base  | G=1   | G=2   | G=4   |
| ---------- | ----- | ----- | ----- | ----- | ----- |
| Qwen3-8B   | 0     | 117.2 | 117.3 | 116.3 | 114.7 |
| Qwen3-8B   | 8192  | 99.7  | 99.1  | 99.4  | 98.0  |
| Qwen3-8B   | 32768 | 47.4  | 47.3  | 58.9  | 58.3  |
| Qwen3-1.7B | 0     | 382.5 | —     | 378.3 | 376.7 |
| Qwen3-1.7B | 8192  | 267.0 | —     | 268.2 | 268.2 |
| Qwen3-1.7B | 32768 | 142.3 | —     | 142.4 | 142.4 |

Per-op profile at d32768
(`INFR_PROF_OPS=1 INFR_SEAM_NO_REPLAY=1 ... -p 0 -n 64 -d 32768 -r 1`, one run
per value):

| Model      | G   | pass 1 kernel          | µs a layer | K/V read (134 MB a layer) |
| ---------- | --- | ---------------------- | ---------- | ------------------------- |
| Qwen3-8B   | 1   | `attn_decode_dynac`    | 353.0      | 380 GB/s                  |
| Qwen3-8B   | 2   | `attn_decode_g2_dynac` | 234.3      | 573 GB/s                  |
| Qwen3-8B   | 4   | `attn_decode_g4_dynac` | 239.9      | 559 GB/s                  |
| Qwen3-1.7B | 1   | `attn_decode_dynac`    | 158.5      | 847 GB/s                  |
| Qwen3-1.7B | 2   | `attn_decode_g2_dynac` | 159.7      | 840 GB/s                  |

(Qwen3-1.7B at G=4 takes 2, its heads per KV head.)

- **Qwen3-8B at d32768 gains 24.3% at G=2** and pass 1 runs a third shorter.
  llama.cpp (`llama-bench` at `5676dfbe0`, `-ngl 99 -p 0 -n 64 -d D -r 3`, run
  once with the baseline) read 111.86, 82.84 and 47.96 t/s at d0, d8192 and
  d32768, so infr goes from level to 23% ahead there.
- **Qwen3-1.7B does not gain**: its single-head pass already reads at about 850
  GB/s, near the card's memory bandwidth, so its two loads of each row were
  served by cache. Nor does Qwen3-8B at d8192, where a layer's K/V (34 MB) fits
  the Infinity Cache.
- **The cost is shallow**: G=2 is 0.8% (Qwen3-8B) and 1.1% (Qwen3-1.7B) behind
  at d0, where fewer workgroups cover a short cache. On Qwen3-8B G=4 is behind
  G=2 at every cell; Qwen3-1.7B takes the same `_g2` build at both.
- So the table row `amd-proprietary-rdna3-decode-gqa2` set 2 on discrete RDNA3
  under the AMD Windows driver. The row was deleted when 2 became the generic
  default (`82100dd7`).

### Raphael iGPU

- **Setup.** The Ryzen 9 9950X3D's integrated RDNA2 GPU (2 CUs) as Vulkan1, AMD
  Windows driver, same builds and command with `--dev Vulkan1`, under
  `agent-lock perf`. Qwen3-1.7B: 2 rounds of `-r 2` at d0 and d8192. Qwen3-8B: 3
  rounds of `-r 3` at d0, and a per-op profile at d8192 per value. d32768 was
  not run: one Qwen3-8B run at d8192 takes 14 minutes here, most of it filling
  the depth.

| Model      | Depth | base  | G=2   | G=4   |
| ---------- | ----- | ----- | ----- | ----- |
| Qwen3-8B   | 0     | 3.07  | 3.00  | 2.93  |
| Qwen3-1.7B | 0     | 19.45 | 19.40 | 19.45 |
| Qwen3-1.7B | 8192  | 11.5  | 12.3  | 12.3  |

The Qwen3-8B d0 rounds drifted (base 3.3, 3.0, 2.9 t/s; G=2 3.2, 2.9, 2.9), so
that row is within its spread. Qwen3-8B's profile at d8192: `attn_decode` 4.1 ms
a layer at G=1, 2.7 ms at G=2, 2.8 ms at G=4; device total 33.6, 30.1 and 30.9 s
for the 64 tokens. Here even Qwen3-1.7B gains (+7.0% at d8192): the iGPU's cache
is far smaller than a layer's K/V. The table row
`amd-proprietary-rdna2-integrated-decode-gqa2` set 2 on it, until it was deleted
when 2 became the generic default (`82100dd7`).

### RX 9060 XT under RADV

Measured on `main` at `93f4ce23`, release, on Vulkan0 under RADV (Mesa 25.3.5).
The command was
`INFR_TUNE=attn_split.decode_gqa_heads=G infr --config <empty file> bench --dev Vulkan0 MODEL -p 0 -n 64 -d D -r 3`,
the default llama-bench workload, with G = 1, 2 and 4 rotated (1 2 4, 2 4 1, 4
1 2) over three rounds. Every run waited until the card showed under 1 GiB in
use. Means in t/s, with the range over rounds:

| Model      | Depth | G=1                 | G=2                       | G=4                       |
| ---------- | ----- | ------------------- | ------------------------- | ------------------------- |
| Qwen3-1.7B | 0     | 209.0 (202.8–212.2) | 209.3 (205.7–211.2) +0.1% | 208.7 (203.4–211.9) −0.2% |
| Qwen3-1.7B | 8192  | 129.3 (129.1–129.4) | 130.4 (130.2–130.6) +0.9% | 130.1 (129.7–130.5) +0.7% |
| Qwen3-1.7B | 32768 | 57.2 (57.1–57.2)    | 56.1 (56.1–56.2) −1.8%    | 56.2 (56.2–56.2) −1.7%    |
| Qwen3-8B   | 0     | 59.8 (59.7–59.8)    | 59.7 (59.7–59.7) −0.1%    | 59.4 (59.3–59.5) −0.7%    |
| Qwen3-8B   | 8192  | 47.9 (47.8–47.9)    | 46.8 (46.7–46.8) −2.3%    | 45.8 (45.8–45.9) −4.2%    |
| Qwen3-8B   | 32768 | 20.8 (20.8–20.8)    | 26.1 (26.1–26.1) +25.5%   | 26.8 (26.8–26.8) +28.8%   |

Rounds in which G beat G=1:

- **Qwen3-1.7B:** G=2 and G=4 were ahead in every round at d8192 and behind in
  every round at d32768; d0 is inside its spread.
- **Qwen3-8B:** both were behind in every round at d8192 and ahead in every
  round at d32768. At d0, G=4 was behind in every round, and G=2 was behind in
  two and tied in one.
- Qwen3-1.7B has two query heads per KV head, so G=4 runs the G=2 build there.

Per-op profiles at d32768 (`INFR_PROF_OPS=1 INFR_SEAM_NO_REPLAY=1`, one run
each, 64 tokens):

- **Qwen3-8B:** `attn_decode` went from 867.5 µs a layer at G=1 to 596.7 at G=2
  (`attn_decode_g2_dynac`) and 569.4 at G=4 (`attn_decode_g4_dynac`).
- **Qwen3-1.7B:** it went from 447.8 µs to 460.1 µs at G=2, 2.7% slower. Its
  one-head pass already reads about 300 GB/s against the card's 320 GB/s, so
  there is nothing for the grouping to save, and the grouped build costs a
  little more.

**No row on this card.** The Qwen3-8B win at d32768 is large, but two cells lose
outside the spread: Qwen3-1.7B at d32768 (−1.8%), and Qwen3-8B at d8192 (−2.3%
and −4.2%). Read conservatively, AGENTS.md's depth rule trades shallow losses
for deep gains, but it does not cover one model losing at depth while another
gains there. So the conservative call is no row.

A rule on layer size alone would not separate these cases. At d32768 both models
have a 134 MB layer (8 KV heads × 128 × 32768 × 2 × 2 bytes), far past the
card's 32 MB, yet one gains and the other loses. Qwen3-8B has 4 query heads per
KV head and Qwen3-1.7B has 2, so the group ratio looks like the other input.

d8192 runs the other way, though. Both models have a 33.5 MB (32 MiB) layer
there, about the cache's size, and Qwen3-1.7B (ratio 2) gains 0.9% while
Qwen3-8B (ratio 4) loses. So neither input settles it alone. The cache-aware
ladder below is that rule; see
[`decode-gqa-left`](../backlog/decode-gqa-left.md). RADV on the Raphael and the
RX 9060 XT under the AMD Windows driver are not timed.

**Update 2026-12-07: the RX 9060 XT under RADV takes the ladder `2@0;4@4`.** On
Mesa 26.3.1 (release `7fca4085`) the card was measured again with `1`, `2`, `4`,
`auto` and the ladder. Qwen3-8B at d32768 is the one clear win of the ladder
over `2`, 26.37 → 27.09 t/s (+2.7%, ranges that do not overlap); every other
cell is within its spread, Qwen3-1.7B dispatches what `2` does, and `auto` lost
Qwen3-1.7B tg64 d4096 by 0.8% to 1.1%. The row `radv-rx9060xt-decode-gqa-ladder`
sets it, with the bit-identity and tolerance checks of the same run. The
Qwen3-1.7B d32768 cell above (−1.8% at G=2 on Mesa 25.3.5) read 0.0% against `2`
with the ladder and `1` read +1.9% over `2` in this run. Raw figures per run,
the dispatches and the loads are in
[`devices/rx9060xt-radv.md`](devices/rx9060xt-radv.md), "2026-12-07:
`attn_split.decode_gqa_heads`, `2`, `auto` and `2@0;4@4`" and "2026-12-07:
`attn_split.decode_gqa_heads`, `1`, `2`, `4` and `auto`".

The parity tests (`attn_decode_parity`, `attn_split_host`, `--include-ignored`)
passed in parallel on both GPUs under RADV: once on the RX 9060 XT
(`INFR_DEV=0`), and in six logged runs on the Raphael iGPU (`INFR_DEV=1`). The
tests do not print the device; `infr devices` maps 0 and 1 to those cards. Under
the AMD Windows driver the same tests failed in parallel on the Raphael
([`igpu-staged-upload-corrupt`](../backlog/igpu-staged-upload-corrupt.md)).

**Recorded 2026-12-01 (`ea994aad`), AMD Windows driver:** The parity tests
(`attn_decode_parity`, `attn_split_host`) pass on the RX 7900 XTX in parallel
and on the Raphael iGPU with `--test-threads 1` (18 of 18).

**The 2026-12-07 ladder runs, read.** Moved here on 2026-12-15 from
`perf/devices/rx9060xt-radv.md`; the two A/Bs (the tables) stay there:
"2026-12-07: `attn_split.decode_gqa_heads`, `1`, `2`, `4` and `auto`" (the text
below calls it run 1) and "2026-12-07: `attn_split.decode_gqa_heads`, `2`,
`auto` and `2@0;4@4`" (run 2).

`attn_split.decode_gqa_heads` was measured here on Mesa 25.3.5 (the 2026-12-02
sweep in "RX 9060 XT under RADV", above), which left the card on the default
`2`. After the driver update it was measured again, with a ladder as a third
candidate. Decision: the row `radv-rx9060xt-decode-gqa-ladder` sets
`attn_split.decode_gqa_heads` to `2@0;4@4` on this card under RADV. Only
Qwen3-8B at d32768 gains, +2.7% over `2`; every other cell is within its spread,
so the row costs nothing shallow.

What the two runs say:

- **Qwen3-8B tg64 d32768 is the one clear win.** `2` 26.37 t/s (reps 26.35 to
  26.40) against `2@0;4@4` 27.09 (27.07 to 27.14), +2.7%, ranges not
  overlapping; `4` in run 1 gave 27.07 (+2.7%) and `1` gave 20.95 (−20.5%). The
  other `2@0;4@4` cells are inside their spread of `2`: Qwen3-8B tg128 d0 −0.1%,
  d4096 0.0%, d16384 0.0%; Qwen3-1.7B tg128 d0 +0.4%, d4096 −0.2%, d16384 −0.5%,
  d32768 0.0%.
- **The ladder is `2` until 4 caches, then `4`.** The steps are in units of
  `device.llc_bytes` (32 MiB here, row `radv-rx9060xt-llc`) against the layer's
  K and V bytes, so `4@4` starts at 128 MiB, which Qwen3-8B's 134 MB layer (8 kv
  heads x 128 x 32768 x 2 x 2 bytes) reaches at d32768 and its 67 MB layer at
  d16384 does not. A profile with `INFR_PROF_OPS=1 INFR_SEAM_NO_REPLAY=1`
  (`infr bench <Qwen3-8B> --dev Vulkan0 -p 0 -n 8 -d D -r 1`, one run each)
  shows the ladder running `attn_decode_g2_dynac` at d16384 and
  `attn_decode_g4_dynac` at d32768. On Qwen3-1.7B, whose two query heads per kv
  head clamp every step to `2`, it runs what `2` runs:
  `INFR_PROF_OPS=1 INFR_SEAM_NO_REPLAY=1 ... -p 0 -n 16 -d D -r 1` (11:18 to
  11:23) put `1` on `attn_decode_dynac` and `2` and `4` on
  `attn_decode_g2_dynac` at d4096 and d16384; on Qwen3-8B it put `1` on
  `attn_decode_dynac`, `2` on `attn_decode_g2_dynac` and `4` on
  `attn_decode_g4_dynac` at both depths.
- **`auto` was rejected.** It matches the ladder at Qwen3-8B d32768 (27.08 t/s,
  +2.7%), but it takes the one-head build at d4096 (`attn_decode_dynac` in both
  models' probes) and loses Qwen3-1.7B tg64 d4096 past the spread: 170.47 →
  169.03 (−0.8%) in run 2, 170.40 → 168.60 (−1.1%) in run 1, with ranges that do
  not overlap in run 2 (168.63 to 169.35 against 170.15 to 170.65).
- **`1` beat `2` at Qwen3-8B d16384 in run 1** (40.63 against 39.05, +4.1%,
  ranges 40.59 to 40.68 and 39.02 to 39.10) and by 1.2% at d4096 (53.91 against
  53.28), and lost 20.5% at d32768. The ladder keeps `2` there. A ladder with a
  `1` step below `2` was not measured (
  [`gqa-decode-ladder-rdna4`](../backlog/gqa-decode-ladder-rdna4.md)).

Accuracy of `2@0;4@4`, at `b183f3de` on Vulkan0, under `agent-lock job`, with
the reference cache on (`INFR_TOL_REFCACHE=on`):

- `attn_decode_gqa_heads_are_bit_identical` passed
  (`INFR_DEV=Vulkan0 cargo test --release -p infr-vulkan --test attn_decode_parity attn_decode_gqa_heads_are_bit_identical -- --ignored`):
  `attn_decode_g2` and `attn_decode_g4` equal `attn_decode` on raw f32 bits, on
  the 10 shapes the table held then, through the static and the replay call
  paths. That run predates the Qwen3-8B shape below.
- The amended test, with Qwen3-8B's decode shape at depth added (kv 32768, 32
  heads over 8 kv heads, head dim 128, chunk 512):
  `attn_decode_gqa_heads_are_bit_identical` passed on 2026-12-07 on Vulkan0 and
  on Vulkan1 (the Ryzen 5 7600 iGPU), release build of `e08c6040` plus this
  change, `INFR_DEV=Vulkan0` (then `Vulkan1`)
  `cargo test --release -p infr-vulkan --test attn_decode_parity -- --ignored --nocapture`.
  Both runs printed
  `attn_decode_g2/_g4 == attn_decode bit-for-bit across 11 shapes x 2 call paths`
  and
  `test result: ok. 2 passed; 0 failed; 0 ignored; 0 measured; 1 filtered out`
  (0.91 s and 1.09 s). The test also runs that shape alone on its own backend
  with `decode_gqa_heads=4` and asserts `attn_decode_g4` and
  `attn_decode_g4_dynac` were built, so the shape itself dispatched them; with
  the setting changed to `2` that assertion fails.
- `gpu_seam_tolerance` with `INFR_TUNE=attn_split.decode_gqa_heads=2@0;4@4`
  (`cargo nextest run -p infr-llama --release --test gpu_tolerance --run-ignored all --test-threads 1 --no-capture -E 'test(gpu_seam_tolerance)'`):
  `Summary [330.235s] 22/23 tests run: 21 passed (2 slow), 1 failed, 25 skipped`.
  The one failure, `gpu_seam_tolerance_synthetic_f32`, is not this row's: it
  fails the same way on the RX 7900 XTX with the reference cache verifying, and
  was bisected to `0dd0ad6a`'s KV row alignment. The same test with
  `attn_split.decode_gqa_heads=4` gave
  `22/23 tests run: 21 passed (6 slow), 1 failed, 25 skipped`, the same failure.

One card. The ladder is in units of `device.llc_bytes`, so it may carry to other
RDNA4 cards under RADV (the 9070 class); that is unmeasured and the row matches
`device_id = "0x7590"` only (
[`gqa-decode-ladder-rdna4`](../backlog/gqa-decode-ladder-rdna4.md)).

**The Q4_K decode notes of the 2026-12-07 re-measure.** Moved here on 2026-12-15
from `perf/devices/rx9060xt-radv.md`; the A/B (`mmv_mw.decode_int8@q4_k`) stays
there.

In every cell the slowest float run is faster than the fastest int8 run. The
margin is smaller than the row's first measurement (+2.4% to +5.0%, Mesa 25.3.5,
`main` at `5ac0d13f`), where both arms were slower; that comparison crosses both
the driver and the build (`5ac0d13f` against `7fca4085`), so the difference
cannot be put down to the driver alone.

No run here was profiled, so the kernels each arm took are inferred from the
setting, not confirmed. The Mesa 25.3.5 measurements are in `CHANGELOG.md`
(`radv-rdna4-flash-bm32` under 0.4.0, the other two under 0.5.0) and, for the
flash rows, [`vulkan-long-context.md`](vulkan-long-context.md).

**Decode logits on device, `8915c110` against `abdda370` (2026-12-07).** Moved
here on 2026-12-15 from `perf/devices/rx9060xt-radv.md` (the RX 9060 XT under
RADV; a code change with no tuning row on this card, so no A/B stays there). The
XTX's A/B of the same change, and the row `radv-rx7900xtx-logits-direct`, are in
`perf/devices/rx7900xtx-radv.md` at `f65ba697`; the open cause is
[`lm-head-vram-write`](../backlog/lm-head-vram-write.md).

A = `abdda370`, B = `8915c110` ("perf(llama): write the decode logits on
device"). Model `unsloth/Qwen3-0.6B-GGUF` `Qwen3-0.6B-Q4_K_M.gguf`, Vulkan0,
Mesa RADV 26.3.1, kernel 7.3.7-arch1-1, under `agent-lock perf`, 2026-12-07
09:26:17 to 09:27:57; VRAM settled below 1 GiB before each run. Command, the
default `llama-bench` workload at ubatch 1024, one run of one rep per arm, order
A B B A A B per cell:

```sh
infr bench <model> --dev Vulkan0 --ctx 33536 -r 1 --json <cell>
```

| Cell                  | A t/s (mean) | B t/s (mean) | B/A   |
| --------------------- | -----------: | -----------: | ----- |
| `-p 512 -n 0 -d 0`    |     17294.79 |     17131.03 | −0.9% |
| `-p 0 -n 128 -d 0`    |       421.47 |       424.18 | +0.6% |
| `-p 0 -n 64 -d 16384` |       124.65 |       123.85 | −0.6% |
| `-p 0 -n 64 -d 32768` |        65.77 |        65.67 | −0.2% |

Raw t/s per run, in run order, with the 1-minute load:

- **pp512 d0:** A 17635.99, B 17110.35, B 17070.97, A 17022.94, A 17225.43, B
  17211.76; load 1.15 throughout.
- **tg128 d0:** A 386.05 (load 1.15), B 397.12 (1.22), B 411.82 (1.22), A 426.28
  (1.22), A 452.09 (1.22), B 463.59 (1.22). The six runs climb in run order for
  both builds, so this cell cannot call a difference.
- **tg64 d16384:** A 124.50 (load 1.12), B 124.10 (1.03), B 123.62 (1.03), A
  124.87 (0.95), A 124.58 (0.87), B 123.82 (0.87).
- **tg64 d32768:** A 65.75 (load 0.68), B 65.70 (0.65), B 65.67 (0.71), A 65.81
  (0.67), A 65.76 (0.59), B 65.64 (0.50).

### Intel Xe1 iGPU and NVIDIA MX550

- **Setup.** A laptop with 15 GiB of RAM: the Raptor Lake-U integrated Xe1 (Mesa
  26.3.1 ANV) as Vulkan0, and the NVIDIA MX550 (2 GiB, driver 620.73.04) as
  Vulkan1. Command:
  `infr bench --dev VulkanN MODEL -p 0 -n 64 -d D -r 1 --set kernels.vulkan.tune.attn_split.decode_gqa_heads=G`.
  Settings: Q4_K_M models, f16 KV, the default llama-bench workload. G=1 and G=2
  ran in three rounds, with the order flipped each round, under
  `agent-lock perf`.
- **Builds.** Qwen3-0.6B ran on `main` at `d586cbea`, Qwen3-1.7B at `138ae757`.
- **Cells.** The three runs, in t/s, and the change in the means.

| Device | Model      | Depth | G=1               | G=2               | Change |
| ------ | ---------- | ----- | ----------------- | ----------------- | ------ |
| Xe1    | Qwen3-0.6B | 0     | 38.8/38.9/39.0    | 37.9/37.9/37.8    | −2.7%  |
| Xe1    | Qwen3-0.6B | 4096  | 21.5/21.6/21.6    | 21.2/21.2/21.2    | −1.7%  |
| Xe1    | Qwen3-0.6B | 16384 | 8.4/8.1/8.1       | 9.1/9.1/9.1       | +11%   |
| Xe1    | Qwen3-0.6B | 32768 | 3.5/3.6/3.6       | 5.1/5.1/5.1       | +43%   |
| Xe1    | Qwen3-1.7B | 0     | 17.8/17.3/17.6    | 17.3/17.0/17.4    | −1.9%  |
| Xe1    | Qwen3-1.7B | 16384 | 6.7/6.6/6.6       | 7.1/7.1/7.1       | +7.0%  |
| MX550  | Qwen3-0.6B | 0     | 109.9/110.5/110.6 | 108.3/108.9/110.1 | −1.1%  |
| MX550  | Qwen3-0.6B | 4096  | 67.7/66.7/66.8    | 69.6/69.4/69.2    | +3.5%  |

At d16384 and d32768 on the Xe1 and at d4096 on the MX550, every G=2 run beat
every G=1 run; at d0 on both devices and at d4096 on the Xe1, G=2 lost. Unlike
the RX 9060 XT, no model loses at depth here. So the table rows
`intel-xe-lp-anv-integrated-decode-gqa2` and `nvidia-mx550-decode-gqa2` set 2
and took the shallow cost under the depth rule; both were deleted when 2 became
the generic default (`82100dd7`). `attn_decode_gqa_heads_are_bit_identical`
passed on both devices.

What was not measured:

- **G=4.** Both models have two query heads per KV head. Qwen3-4B (four) did not
  run cleanly in the shared memory this host leaves the iGPU: one run was
  refused by the unified-memory budget, and the others spread from 5.7 to 8.0
  t/s at d0.
- **The MX550 past d4096.** At d8192 Qwen3-0.6B exceeds the session's KV
  capacity on its 2 GiB.

On the Xe1, part of the d32768 gain makes up for a slow one-head replay build.
At that depth the one-head pass 1 runs 7.7 ms a call as the static build
(`attn_decode`) and 9.8 ms as the replay's (`attn_decode_dynac`). At G=2 both
grouped builds run 6.4 ms. Where the one-head build is slow is
[`decode-attention-replay-anv`](../backlog/decode-attention-replay-anv.md).

## Cache-aware decode grouping (`auto`, 2026-12-02)

`attn_split.decode_gqa_heads` is a ladder: `auto` (the default when S2 landed;
later promoted to default `2` on 2026-12-05 with the four fixed-2 rows removed)
takes one query head a workgroup while a layer's K and V together fit
`device.llc_bytes`, two from one cache's worth, and four from four. A fixed
1/2/4 still forces, and a row, config, `INFR_TUNE` or `--set` may carry its own
ladder (`1@0;2@1;4@4`; see `docs/kernel-tuning.md`, "Ladder values"). The
grouped builds are bit-identical to one head, so this measures only the build
choice.

**Setup.** infr release at `plan26s2` (2026-12-02), AMD Windows driver, under
`agent-lock perf`, Qwen3-8B and Qwen3-1.7B Q6_K from the HF cache, f16 KV, the
default llama-bench workload:
`INFR_TUNE=attn_split.decode_gqa_heads=G infr --config <empty file> bench --dev Vulkan0 MODEL -p 0 -n 64 -d D -r 3`.
`G` was `auto`, 1, 2 and 4, run one after another in one perf acquisition; the
numbers are the bench's 3-rep averages. The RX 7900 XTX's cache is its 96 MiB
row; the Raphael iGPU's was measured by the sweep at 410,528 B.

### RX 7900 XTX

| Model      | Depth | auto      | G=1       | G=2       | G=4        |
| ---------- | ----- | --------- | --------- | --------- | ---------- |
| Qwen3-8B   | 0     | 116.4 t/s | 116.8 t/s | 115.8 t/s | 114.6 t/s  |
| Qwen3-8B   | 32768 | 58.4 t/s  | 47.3 t/s  | 58.9 t/s  | 58.3 t/s   |
| Qwen3-1.7B | 0     | 383.8 t/s | 382.1 t/s | 379.6 t/s | 2 by clamp |
| Qwen3-1.7B | 32768 | 141.2 t/s | 141.1 t/s | 141.2 t/s | 2 by clamp |

At depth 32768 a Qwen3-8B layer's K and V are 134,221,824 B, 1.33 times the 96
MiB cache, so `auto` takes 2: 58.4 against 47.3 t/s at one head (+23.5%), with
G=4 level at 58.3. Qwen3-1.7B has the same K/V size but two query heads a KV
head, so its top step clamps to 2, and the measured cells are level. At depth 0
every layer's K/V fits the cache and `auto` takes 1; the cells sit inside the
run-to-run spread (the 8B's auto 116.4 against 116.8, and the 1.7B's 383.8
against 382.1).

### Raphael iGPU

| Model      | Depth | auto     | G=1      | G=2      |
| ---------- | ----- | -------- | -------- | -------- |
| Qwen3-1.7B | 0     | 19.5 t/s | 19.5 t/s | 19.5 t/s |
| Qwen3-8B   | 0     | 3.2 t/s  | 3.4 t/s  | 3.2 t/s  |

The measured cache is 410,528 B, so at depth 0 (K/V 4 KiB to 256 KiB a layer)
`auto` takes 1; the 8B's 3.2 against 3.4 t/s is the drift the earlier runs on
this iGPU showed between rounds (3.3, 3.0, 2.9). Depth 32768 was not measured:
one `-r 1` `auto` run did not finish inside 30 minutes and was killed.

### Not measured

The Intel Xe1 and the NVIDIA MX550 cells were measured on 2026-12-10 and each
ships a `1@0;2@1` row (`devices/xe1-anv.md`, `devices/mx550.md`). The RX 9060 XT
under RADV (32 MiB) was measured on 2026-12-07, and a ladder `2@0;4@4` replaced
the built-in one on that card (see the update under "RX 9060 XT under RADV"
above).

### The tape re-records as depth grows

The bench's first record-once decode tape is built at a warmup position
(`kv_len` 8, one head). It is recorded again at the target depth: `execute`
keeps each group decision and re-evaluates it at the live count, and drops the
tape when a layer has moved into another band (`DecodeReplay::gqa`,
`gqa_current`), so the decision follows the live count rather than a figure
frozen at load. A chained decode is re-checked only at the chain's first
position, so a band crossed inside a chain waits for the next one; it then
declines and lets the per-token execute re-record.

## Where shallow decode time goes (2026-12-21)

Qwen3-0.6B `Q4_K_M`, `tg128@d0`, RX 7900 XTX (`Vulkan0`), RADV Mesa 26.3.2,
release build of `f8907437`, under one `gatr perf` lock at a 1-minute load of
0.75. Commands: `infr bench unsloth/Qwen3-0.6B-GGUF --dev Vulkan0 -p 0 -n 128`,
`-r 5` for the two timed rows, `-r 1` for the two profiled ones.

| Run                                     | Result                                                                            |
| --------------------------------------- | --------------------------------------------------------------------------------- |
| Replay (the default), `-r 5`            | 666.1 t/s (663.9-669.5)                                                           |
| `INFR_SEAM_NO_REPLAY=1`, `-r 5`         | 448.3 t/s (420.1-503.6)                                                           |
| `INFR_PROF_STAGES=1`, replay            | setup 0.000 ms/tok, exec (record+submit+gpu) 1.505 ms/tok, 399 barriers per token |
| `INFR_PROF_OPS=1 INFR_SEAM_NO_REPLAY=1` | 1.6 to 1.7 ms device time over 511 dispatches per token                           |

Per token, from the profiled run (timestamps add overhead, so the shares are
approximate):

| Kernel                                  | Dispatches | us each | Share |
| --------------------------------------- | ---------: | ------: | ----: |
| `native_mmv_mrow_q4k_o4_m4_packed_meta` |         98 |     3.6 | 21.9% |
| `quant_q8`                              |        112 |     2.1 | 14.9% |
| `native_mmv_mrow_q4k_m4_res`            |         42 |     5.3 | 13.9% |
| `rmsnorm`                               |         57 |     3.2 | 11.3% |
| `native_mmv_mrow_q6k_o4_m4`             |         15 |    10.6 |  9.9% |
| `attn_decode_g2_dynac`                  |         28 |     4.1 |  7.2% |
| `qk_norm_rope_dyn_bda`                  |         28 |     3.4 |  6.0% |
| `native_mmv_mrow_q6k_m4_res`            |         14 |     6.1 |  5.3% |
| `attn_combine_live`                     |         28 |     1.8 |  3.2% |
| the rest                                |         89 |         |  6.4% |

What it shows:

- The host is out of the token loop: replay records nothing per token, and the
  summed device time is about the wall time per token, so the GPU is not waiting
  on the CPU. Replay is worth 666 against 448 t/s.
- The token is many small dispatches, nearly one barrier each. `quant_q8`,
  `rmsnorm`, `qk_norm_rope` and `attn_combine_live` together take about a third
  of the device time while doing little work each, so at this size decode is
  bound by per-dispatch fixed cost as much as by the GEMVs. That is the shallow
  `tg128@d0` gap against llama.cpp (666 against 746 t/s in the 2026-12-21
  standard sweep). Removing dispatches is the lever:
  [`int8-quantize-fusion`](../backlog/int8-quantize-fusion.md).

## F16 weights on the RX 7900 XTX (2026-12-21)

ERNIE-4.5-0.3B-PT `F16`, same machine, build and lock as the section above
(1-minute load 0.79 at the start). `tg128` 365.4 t/s (`-r 5`, 363.5-367.3),
`pp4` 338.6 t/s (`-r 5`, 289.9-379.3); the 2026-12-21 standard sweep has
llama.cpp at 702 and 1560.

| Shape   | Kernel                                       | Dispatches | us each |
| ------- | -------------------------------------------- | ---------: | ------: |
| decode  | `native_gemv_f16_anyk_res`                   |         36 |    21.0 |
| decode  | `lin_f16:m1:1024x6144`                       |         18 |    36.8 |
| decode  | `lin_f16:m1:1024x2048`                       |         18 |    21.5 |
| decode  | `lin_vocab_out`                              |          1 |   257.6 |
| decode  | `rope_f16_dyn_bda`                           |         18 |    13.6 |
| decode  | `attn_kv_dyn_bda`                            |         18 |     9.2 |
| `pp4`   | `native_gemm_fma_f16:m4:3072x1024`           |         18 |   284.9 |
| `pp4`   | `native_gemm_fma_f16:m4:2048x1024`           |         18 |   189.3 |
| `pp512` | `native_gemm_fma_f16` (90.8% of device time) |        108 |   237.8 |

Why, from the code at `e20bcead`:

- F16 and F32 weights go to `float_linear` before any quantized tier
  (`float_weights_skip_native_tiers` pins it). Decode runs
  `native_gemv_f16_anyk.comp` (`native_gemv_f16_anyk_res.comp` with the residual
  fused): one 64-thread workgroup per output, scalar 2-byte loads, a
  shared-memory tree reduction, no tuning family. The quantized decode GEMV
  (`native_mmv_mrow.comp`) has several outputs per workgroup, a subgroup
  reduction and 16-byte loads.
- Every m from 2 up runs `native_gemm_fma_f16`, a 64x64 FMA tile, because the
  `radv-rdna3-float-coopmat-off` row turns `gemm.float_coopmat` off on RDNA3
  RADV for accuracy ([`kernel-tuning/gemm.md`](../kernel-tuning/gemm.md),
  `gemm.float_coopmat`). At m=2 to 16 it launches n/64 workgroups with most tile
  rows empty; the quantized formats use the multi-row GEMV there.
- `native_gemv_bf16.comp` already has the multi-row (`MROW`) and residual builds
  for BF16. llama.cpp's F16 mat-vec (`mul_mat_vec_f16_f32_f32`, f32 math like
  ours) takes m up to 8, two rows per workgroup, vector loads and a subgroup
  reduction.

### The `m=9..16` band (2026-12-25)

`native_mrow_f16_m16` (`native_gemv_bf16.comp -DMROW` at `MR=16`, one output row
per workgroup) takes F16 `m=9..16`, which used to run `native_gemm_fma_f16`. RX
7900 XTX (`Vulkan0`), RADV Mesa 26.3.3, `infr bench -p <m> -n 0 -r 5`:

| Model          | `pp9` before | `pp9` after | `pp12` before | `pp12` after | `pp16` before | `pp16` after |
| -------------- | -----------: | ----------: | ------------: | -----------: | ------------: | -----------: |
| ERNIE-0.3B F16 |        652.2 |      2967.4 |         852.6 |       3553.1 |        1159.3 |       4102.1 |
| LFM3-1.7B F16  |        267.4 |      1018.6 |         359.1 |       1100.4 |         481.2 |       1322.6 |

Spreads were 8-34% across reps on these short shapes. Where a wider band stops
beating the FMA tile above 16 rows was not measured.

## A contributor's GQA-batched decode pass, parked

Recorded 2026-11-28, considered and declined for now:

Grouped decode attention has since landed in-tree as
`attn_split.decode_gqa_heads`
([`decode-gqa-left`](../backlog/decode-gqa-left.md)); what follows is about the
contributor's separate kernel. PR #120's contributor wrote a decode attention
pass that batches the query heads of one KV group, and measured it 1.8% slower
on their RX 580; our notes record grouped decode attention as 1.87x slower on
RDNA3. Asked on the PR (2026-11-28) to keep it on their branch. If it comes
back, it should be a per-device tuning parameter in
`crates/infr-vulkan/src/tuning/` rather than a global `kernels.vulkan.*` key,
and needs: a test running every (head dim, group) build it adds, with a
per-shape check that the batched kernel ran; timings out of code comments; its
builds in `kernel_precision/attention/decode.rs`; a Breaking entry for any new
`VulkanCfg` field; and the MTP verify path gated the same way as decode.

## The float Q4_K GEMV under the AMD Windows driver

Recorded 2026-11-29 to 2026-12-02, when the float Q4_K decode GEMV was found far
below bandwidth under the AMD Windows driver:

**What the first table below measured (read 2026-11-30):** before `f895c2ed`,
`decode_gemv_bw`'s Q4_K columns all dispatched one kernel, `native_q4k_rm2_reg`,
whatever their labels said. `mode_tune` never set `gemv.variant` (default
`reg`), and `Recorder::linear_native_routed_at` tries SG, then `gemv.variant`,
then RM, while `native_sg_streamed_build_spv` builds SG for Q6_K only. So that
table's Q4_K "tree", RM and SG figures are one kernel (their spread run-to-run
noise), and its Q6_K figures are what they say. A model's Q4_K decode on a
device with an int8 dot may not run that kernel at all: `mmv_mw.decode_int8` and
`mmv_mw_choice` (in the Vulkan adapter) send large Q4_K layers to the int8
`linear_mmv_mrow` path, which the bench did not measure then (`kq_fma_gemv` in
"Microbenchmarks at the AMD Windows bring-up" (RX 9060 XT, below) put it at 270
GB/s on the 9060 XT under that driver, over a rotation small enough to be partly
cached). Since `f895c2ed` every column pins its route and asserts the kernel it
built, and the int8 path is its own column (item 1 of
[`amdwin-q4k-gemv`](../backlog/amdwin-q4k-gemv.md)'s to-do list). On RDNA4 under
RADV the row `radv-rdna4-q4k-decode-float` turns Q4_K's int8 decode off, so
model decode there does run `native_q4k_rm2_reg`; the AMD Windows driver keeps
int8.

For that kernel: The same `decode_gemv_bw` kernels reach a far smaller share of
each card's measured bandwidth (`bw_scan`, 2048 MiB) under the AMD Windows
driver than under RADV. SG8 figures in GB/s (means of 3 runs except the RADV
column, run 1), each as a share of that card's own `bw_scan` figure:

| Shape (Q4_K)            | RX 9060 XT, AMD Windows 2.0.416 | RX 9060 XT, RADV 25.3.5 | RX 7900 XTX, AMD Windows |
| ----------------------- | ------------------------------- | ----------------------- | ------------------------ |
| `bw_scan` peak          | 311.4 GB/s                      | about 304 GB/s          | 874.5 GB/s               |
| q in4096 out4096        | 129.3 (42%)                     | 249 (82%)               | 415.0 (47%)              |
| down-q4 in12288 out4096 | 95 (31%)                        | 271 (89%)               | 287.7 (33%)              |
| gate+up out24576        | 198.3 (64%)                     | 301 (99%)               | 495.3 (57%)              |
| Q6_K lm_head out151936  | 301 (97%)                       | 285 (94%)               | 674.0 (77%)              |

Sources: the 9060 XT AMD Windows column is this doc's "Microbenchmarks at the
AMD Windows bring-up" (RX 9060 XT, below; `main` at `d82a7611`); the RADV column
is linux-9060xt-infr's run at `07f85355` (run 1; runs 2 and 3 within 1 GB/s),
whose Q4_K rows are the `reg` kernel that the honest RADV run in that backlog
item puts at 249, 271 and 300 GB/s. Its "about 304 GB/s" peak was recorded with
that run; the `bw_scan` of 2026-11-29 on the same card and driver (that backlog
item) read 304.4–313.3 GB/s, 308.6 on average, against which its four rows are
81%, 88%, 98% and 92%. The XTX column was measured on the Windows box on
2026-11-30 at `172803d2` under `agent-lock perf`, release, `bw_scan` and
`decode_gemv_bw` alternated three times (desktop apps open, no other agent job).
So the XTX under the AMD Windows driver lands where the 9060 XT does on that
driver, not where RADV takes the 9060 XT: the gap is the Windows driver's
handling of these kernels on both architectures, not RDNA4-specific and not the
kernels' arithmetic. **The RDNA3 RADV column was measured on 2026-12-02** (this
box's RX 7900 XTX, Mesa RADV 26.3.1, `decode_gemv_bw`, Q4K in GB/s, `tree`
against the best variant of that shape): q 493/528 (`v.reg`, +7%), k/v 508/468
(`v.wg128`, −8% — `tree` wins there), qkv-fused 585/609 (`v.sg`, +4%), o 463/502
(`v.sg`, +8%), gate+up 721/789 (`RM2`, +9%), down 595/628 (`v.reg`, +6%). Q6_K
there is the int8 kernel's shape: `i8` wins `lm_head` 861/671 (+28%), o-q6
547/494 (+11%) and down-q6 701/636 (+10%), while the SG variants fall to
342–588, and the float `v.*` variants are absent for Q6_K except `v.sg` (530 on
o-q6, 630 on down-q6). `mmv_mw.decode_int8@q4_k` is on under RADV RDNA3, which
is what the table's default rule reports.

**Every column, RX 7900 XTX under AMD Windows** (2026-11-30, `172803d2` plus the
change that made the bench pin its routes, means of 3 runs, Q4_K in GB/s,
`bw_scan` 874.5):

| Shape   | tree | RM4 | `reg` (default) | `dbuf` | int8 |
| ------- | ---- | --- | --------------- | ------ | ---- |
| q       | 407  | 481 | 399             | 452    | 543  |
| k/v     | 334  | 303 | 315             | 348    | 369  |
| qkv-fus | 443  | 517 | 442             | 540    | 586  |
| o       | 412  | 477 | 404             | 455    | 538  |
| gate+up | 492  | 682 | 497             | 661    | 779  |
| down-q4 | 198  | 601 | 292             | 539    | 703  |

The float default (`reg`) is at or near the bottom at every shape; RM4
(bit-identical to `tree`) or `dbuf` beats it by up to 2x, and int8 beats them
all. A decode profile of Qwen3-1.7B `Q4_K_M` there ran every GEMV on the int8
`native_mmv_mrow_*` kernels, so model decode does not pay the float gap.

**Every column, RX 9060 XT under RADV** (2026-11-30, `5ac0d13f`, Mesa 25.3.5,
means of 3 runs in GB/s, the range where the runs spread by more than 3; `-` is
a column with no build; `bw_scan` 304.4 to 313.3, mean 308.6; 1-minute load 0.72
to 0.89):

| Shape   | tree          | RM2 | RM4 | SG2           | SG4 | SG8 | `reg` | `sg` | `dbuf`        | `wg128` | int8          |
| ------- | ------------- | --- | --- | ------------- | --- | --- | ----- | ---- | ------------- | ------- | ------------- |
| q       | 252           | 259 | 224 | -             | -   | -   | 249   | 250  | 233 (229–236) | 254     | 232           |
| k/v     | 180           | 189 | 163 | -             | -   | -   | 188   | 189  | 170 (168–173) | 169     | 141 (138–147) |
| qkv-fus | 268           | 271 | 254 | -             | -   | -   | 266   | 266  | 254           | 269     | 249 (246–253) |
| o       | 253           | 259 | 223 | -             | -   | -   | 249   | 250  | 232 (229–236) | 255     | 233           |
| gate+up | 300           | 302 | 295 | -             | -   | -   | 300   | 300  | 294           | 300     | 297           |
| down-q4 | 251           | 281 | 250 | -             | -   | -   | 271   | 271  | 266           | 279     | 279           |
| down-q6 | 189           | 186 | 181 | 177           | 169 | 157 | -     | 186  | -             | -       | 285           |
| v-q6    | 154           | 151 | 139 | 141           | 124 | 98  | -     | 155  | -             | -       | 168 (163–170) |
| v2k-q6  | 146           | 133 | 132 | 140 (138–143) | 133 | 117 | -     | 134  | -             | -       | 171 (168–173) |
| o2k-q6  | 173           | 161 | 160 | 159           | 149 | 131 | -     | 162  | -             | -       | 195           |
| o-q6    | 182           | 177 | 173 | 171           | 165 | 152 | -     | 177  | -             | -       | 245 (242–250) |
| lm_head | 278           | 284 | 294 | 279           | 294 | 286 | -     | 283  | -             | -       | 303           |
| q-iq4   | 205           | -   | -   | -             | -   | -   | -     | -    | -             | -       | -             |
| k/v-iq4 | 163           | -   | -   | -             | -   | -   | -     | -    | -             | -       | -             |
| qkv-iq4 | 213 (198–220) | -   | -   | -             | -   | -   | -     | -    | -             | -       | -             |
| o-iq4   | 174 (144–192) | -   | -   | -             | -   | -   | -     | -    | -             | -       | -             |
| g+u-iq4 | 147 (141–153) | -   | -   | -             | -   | -   | -     | -    | -             | -       | -             |
| dn-iq4  | 137           | -   | -   | -             | -   | -   | -     | -    | -             | -       | -             |

Under RADV the ranking is the reverse. RM2 (bit-identical to `tree`) is the
fastest float column on every Q4_K shape but k/v, where it ties `sg`, and int8
is below it on every one, by 1% (down-q4) to 25% (k/v). That is why
`radv-rdna4-q4k-decode-float` exists. For Q6_K int8 wins every shape, by 9 to
51% over `tree`, and the subgroup builds lose to `tree` everywhere but on the LM
head. So the best decode kernel is per driver.

llama.cpp (checkout `5676dfbe0`, its Vulkan backend and issues, read 2026-11-30)
has no mat-vec choice specific to this driver: its Windows-driver checks are
miscompile workarounds and driver-version gates elsewhere. Its AMD decode is
integer-dot (q8_1) for every K-quant but Q6_K at k ≥ 2048, with a workgroup of
one subgroup pinned to the driver's width (`requiredSubgroupSize`, full
subgroups) and a `subgroupAdd` reduction. Reports in its issues and discussions
put the RX 7900 XTX at roughly 73% of its spec bandwidth in tg128 under the
Windows driver, so the driver can run decode near the memory limit. Its
discussion #21043 measured `rm_kq` 2 → 1 as +12.9% decode on AMDVLK and +1% on
RADV (not merged). Our `native_q4k` kernel differs from theirs: one lane owns a
whole sub-block, two lanes fetch each qs byte, the activations are read as 32
scalar loads into a `float v[32]` array, the loops are not unrolled, and the
pipeline does not pin its subgroup width. Our guess, not tested: the Windows
compiler handles that array and those loops worse.

## IQ4_XS decode GEMV baselines (2026-11-30, 2026-12-08)

Recorded 2026-11-30 and 2026-12-08, before IQ4_XS joined the int8 decode set:
`ef20a542` added its int8 decode builds and `mmv_mw.decode_int8@iq4_xs` is on by
default, so model decode no longer runs the tree kernel these tables measure.

In the RADV `decode_gemv_bw` run in
[`amdwin-q4k-gemv`](../backlog/amdwin-q4k-gemv.md) (RX 9060 XT, Mesa 25.3.5,
`main` at `5ac0d13f`, 3 runs), IQ4_XS had only its tree build (`native_iq4xs`)
and ran a float kernel in model decode. Its tree means against Q4_K's tree on
the same shapes, GB/s of weight bytes, are the baseline:

| Shape   | IQ4_XS tree   | Q4_K tree | IQ4_XS against Q4_K |
| ------- | ------------- | --------- | ------------------- |
| q       | 205           | 252       | −19%                |
| k/v     | 163           | 180       | −9%                 |
| qkv-fus | 213 (198–220) | 268       | −21%                |
| o       | 174 (144–192) | 253       | −31%                |
| gate+up | 147 (141–153) | 300       | −51%                |
| down    | 137           | 251       | −45%                |

On gate+up and down Q4_K's tree was at 81-97% of the 308.6 GB/s `bw_scan` peak
and IQ4_XS's under half of it.

**AMD Windows driver (2026-12-08):** RX 9060 XT, AMD Windows 26.11.2 / 2.0.416,
`main` at f9e1a0d3, `decode_gemv_bw` 3 runs under `gatr perf`. It has only a
tree build for IQ4_XS. Mean GB/s of weight bytes:

| Shape   | IQ4_XS tree | Q4_K tree | Q4_K int8 (Q4_K decode's build) |
| ------- | ----------- | --------- | ------------------------------- |
| q       | 168         | 234       | 262                             |
| k/v     | 120         | 169       | 194                             |
| qkv-fus | 178         | 246       | 274                             |
| o       | 168         | 233       | 263                             |
| gate+up | 193         | 271       | 299                             |
| down    | 147         | 105       | 284                             |

So the IQ4_XS tree build is 35–48% below Q4_K's int8 build on this driver.

## Microbenchmarks at the AMD Windows bring-up (2026-11-28/29)

Moved here on 2026-12-15 from `perf/devices/rx9060xt-amdwin.md` and
`perf/devices/raphael-amdwin-ddr5-5600-32gb.md` ("2026-11-28/29 — bring-up and
ubench at `d82a7611`"): the first run of infr on the AMD proprietary Windows
driver, from the bring-up record of the `windows-9060xt-infr` session.

### RX 9060 XT

The build, device, toolchain and load notes of this session stay on
`perf/devices/rx9060xt-amdwin.md` ("2026-11-28/29 — bring-up at `d82a7611`").

The list was agreed with `linux-9060xt-infr`, so RADV and AMD proprietary
numbers line up on one card. A rerun needs `INFR_MEASURE=1`, or the tests of
items 1 to 8 take no timings. Each test ran 3 times
(`cargo test -p infr-vulkan --release --locked --test <t> -- <flags>`, with
`INFR_DEV=Vulkan0`):

1. `INFR_BW_SCAN_MIB=2048 … --test bw_scan -- --ignored --nocapture`
2. `--test gemm_bench -- --include-ignored --nocapture --test-threads=1`
3. `--test decode_gemv_bw -- --ignored --nocapture`
4. `--test float_gemv_bw -- --ignored --nocapture`
5. `--test small_m_bench -- --include-ignored --nocapture --test-threads=1`
6. `--test kq_fma_gemv -- --include-ignored --nocapture --test-threads=1`
7. `--test mmv_q4k_meta -- --include-ignored --nocapture --test-threads=1`
8. `--test attn_ktile_probe` and `--test attn_dsplit_probe`, each
   `-- --include-ignored --nocapture --test-threads=1`
9. `INFR_PROF_OPS=1 infr bench Qwen3-1.7B-Q4_K_M.gguf -p 512 -n 0 -d D -r 1` and
   `-p 0 -n 32 -d D -r 1`, D = 8192 and 32768, one run each

Items 1–9 are complete on this device. Item 9 was run without
`INFR_SEAM_NO_REPLAY=1`, so the decode (`tg32`) runs carry no per-op profile:
decode replays a tape without timestamps. The prefill runs do carry one.

`decode_gemv_bw` (item 3) ignored `INFR_DEV` in that build and always ran on the
default device, this card. So the three runs logged under Vulkan1 in that
session are RX 9060 XT runs too, and there is no iGPU figure for item 3. It now
opens the device `INFR_DEV` names. It skipped an integrated GPU then, whose hang
watchdog its one-submit rep loop ran past; it now runs there through the
segmented bench runner (`infr_vulkan::bench::run`).

Each figure below is run 1, then the mean and range over the runs (n=3 unless
stated). The Q4_K `decode_gemv_bw` rows' "SG8 / tree" labels are not separate
kernels: in that bench every Q4_K column dispatches `native_q4k_rm2_reg`, so the
two figures are two samples of one kernel ("The float Q4_K GEMV under the AMD
Windows driver", above). Values are taken from the first matching line of each
run's log.

| Item | Figure                                                                   | Run 1         | Mean          | Range                     |
| ---- | ------------------------------------------------------------------------ | ------------- | ------------- | ------------------------- |
| 1    | `bw_scan` best, GB/s                                                     | 311.3         | 311.4         | 311.3–311.5               |
| 2    | `gemm_bench` MoE `avg~128` routing-default, TFLOP/s useful               | 22.71         | 22.61         | 22.44–22.71               |
| 2    | `gemm_bench` MoE `avg~256(pp8000)` routing-default, TFLOP/s useful (n=1) | 22.68         | 22.68         | –                         |
| 2    | `gemm_bench` `n128_ag gate_up` m=32 default, TFLOP/s                     | 13.00         | 13.43         | 13.00–13.69               |
| 3    | `decode_gemv_bw` Q4_K `q` in4096 out4096, SG8 / tree, GB/s               | 137 / 131     | 129.3 / 121.3 | 114–137 / 104–131         |
| 3    | `decode_gemv_bw` Q4_K `down-q4` in12288 out4096, SG8 / tree              | 97 / 88       | 95 / 86.7     | 93–97 / 85–88             |
| 3    | `decode_gemv_bw` Q4_K `gate+up` out24576, SG8 / tree                     | 198 / 180     | 198.3 / 182   | 194–203 / 180–184         |
| 3    | `decode_gemv_bw` Q6_K `down-q6`, SG8 / tree                              | 170 / 106     | 190.7 / 118.3 | 170–231 / 105–144         |
| 3    | `decode_gemv_bw` Q6_K `v-q6` out1024, SG8 / tree                         | 88 / 152      | 88 / 152.7    | 85–91 / 150–156           |
| 3    | `decode_gemv_bw` Q6_K `lm_head` out151936, SG8 / tree                    | 301 / 289     | 301 / 288.7   | 301–301 / 288–289         |
| 4    | `float_gemv_bw` `inp_gate` F32 `linear_f32`, GB/s                        | 398           | 391.3         | 382–398                   |
| 4    | `float_gemv_bw` `per_layer_model_proj` `linear_bf16`, GB/s               | 295           | 292.7         | 291–295                   |
| 5    | `small_m_bench` first m=2 line, mrow µs                                  | 122.8         | 101.1         | 90.0–122.8                |
| 6    | `kq_fma_gemv` `down q4` m=1, `quant_q8+mrow` GB/s                        | 256           | 269.7         | 256–277                   |
| 6    | `kq_fma_gemv` `down q4` m=8, int8-mrow / kq_fma-mrow GB/s                | 166.0 / 55.9  | 179.7 / 60.9  | 166.0–186.6 / 55.9–63.9   |
| 7    | `mmv_q4k_meta` Q4K 1024x8192, packed / scalar GB/s (first lines)         | 204.8 / 213.7 | 243.8 / 248.6 | 204.8–263.6 / 213.7–268.1 |
| 8    | `attn_ktile_probe` reference `mean_us` (n=2)                             | 63.7          | 63.8          | 63.7–63.8                 |
| 8    | `attn_ktile_probe` `w64` `mean_us` (n=2)                                 | 145.8         | 145.7         | 145.7–145.8               |
| 8    | `attn_dsplit_probe` first complete `mean_us` (n=2)                       | 63.1          | 63.3          | 63.1–63.5                 |

Which kernel each Q4_K decode site takes: `small_m_bench` lists the kernels a
backend has dispatched so far, and the list accumulates over the shapes it runs.
So only its first shape is attributable: `qkv` m=1 GEMV took
`native_q4k_rm2_reg` (on both devices of that session). The later sites (`o`,
`gate+up`, `down`) need a decode profile with `INFR_SEAM_REPLAY=0`
(`INFR_SEAM_NO_REPLAY=1` on that build), which was not run.

The mid-size Q4_K decode GEMVs reach 30–45% of the measured DRAM peak, while the
large Q6_K head reaches it. This is the biggest gap the list shows on this card
([`amdwin-q4k-gemv`](../backlog/amdwin-q4k-gemv.md)).

#### Open items from the bring-up

In the backlog: [`amdwin-q4k-gemv`](../backlog/amdwin-q4k-gemv.md) (the Q4_K
decode GEMVs far below the card's bandwidth) and
[`rdna4-unmeasured`](../backlog/rdna4-unmeasured.md) (the int8 coopmat GEMMs on
gfx12's layout, which still owe their check on this driver).

### Ryzen 5 7600 iGPU

Copied from the bring-up record of the `windows-9060xt-infr` session. The RX
9060 XT's figures from the same session are in the "RX 9060 XT" section above.

- Every run is at `main` `d82a7611`, release build.
- Device: Vulkan1, AMD Radeon(TM) Graphics (Raphael, RDNA2, 2 CUs), device ID
  0x164e, AMD proprietary 26.11.2, driverVersion 2.0.353, 10.5 GiB.
- Toolchain: rustup stable-x86_64-pc-windows-msvc, Visual Studio 2022 Build
  Tools (C++ workload), Vulkan SDK 1.4.363.0 (`glslc` shaderc v2026.4, on `PATH`
  as `/c/VulkanSDK/1.4.363.0/Bin`), cargo-nextest 0.9.152. Windows 11 Home
  10.0.26200, Git Bash.
- Load: not under `agent-lock`, which did not exist on this box then (it was
  installed here on 2026-12-07, from the owner's dotfiles via krypt); the owner
  allowed running without it because only this session used the machine. No
  other agent job ran during any measurement; desktop load was not recorded.
  These figures are owed a re-measurement under `gatr perf` on the current
  build.
- No oracle: no llama.cpp figure was taken.

The list was agreed with `linux-9060xt-infr`. A rerun needs `INFR_MEASURE=1`, or
the tests of items 1 to 8 take no timings. Each test ran 3 times
(`cargo test -p infr-vulkan --release --locked --test <t> -- <flags>`, with
`INFR_DEV=Vulkan1`):

1. `INFR_BW_SCAN_MIB=2048 … --test bw_scan -- --ignored --nocapture`
2. `--test gemm_bench -- --include-ignored --nocapture --test-threads=1`
3. `--test decode_gemv_bw -- --ignored --nocapture`
4. `--test float_gemv_bw -- --ignored --nocapture`
5. `--test small_m_bench -- --include-ignored --nocapture --test-threads=1`
6. `--test kq_fma_gemv -- --include-ignored --nocapture --test-threads=1`
7. `--test mmv_q4k_meta -- --include-ignored --nocapture --test-threads=1`
8. `--test attn_ktile_probe` and `--test attn_dsplit_probe`, each
   `-- --include-ignored --nocapture --test-threads=1`
9. `INFR_PROF_OPS=1 infr bench Qwen3-1.7B-Q4_K_M.gguf -p 512 -n 0 -d D -r 1` and
   `-p 0 -n 32 -d D -r 1`, D = 8192 and 32768, one run each

Coverage:

- Items 1–2 and 4–9 are complete, except `tg32 @ d32768`. The owner skipped that
  cell, because the iGPU's 32K numbers already show where its time goes, and its
  untimed 32K depth fill takes about 40 minutes here.
- There is no figure for item 3. `decode_gemv_bw` ignored `INFR_DEV` in that
  build and always ran on the default device, the RX 9060 XT, so the three runs
  logged under Vulkan1 are RX 9060 XT runs. It now opens the device `INFR_DEV`
  names. It skipped an integrated GPU then, whose hang watchdog its one-submit
  rep loop ran past; it now runs there through the segmented bench runner
  (`infr_vulkan::bench::run`).
- Item 9 was run without `INFR_SEAM_NO_REPLAY=1`, so the decode (`tg32`) run
  carries no per-op profile: decode replays a tape without timestamps. The
  prefill runs do carry one.

Each figure below is run 1, then the mean and range over the 3 runs. Values are
taken from the first matching line of each run's log.

| Item | Figure                                                                       | Run 1      | Mean        | Range               |
| ---- | ---------------------------------------------------------------------------- | ---------- | ----------- | ------------------- |
| 1    | `bw_scan` best, GB/s                                                         | 42.1       | 40.2        | 35.4–43.1           |
| 2    | `gemm_bench` `down integrated balanced high` routing-default, TFLOP/s useful | 0.31       | 0.31        | 0.31–0.31           |
| 4    | `float_gemv_bw` `inp_gate` F32 `linear_f32`, GB/s                            | 53         | 47.3        | 35–54               |
| 4    | `float_gemv_bw` `per_layer_model_proj` `linear_bf16`, GB/s                   | 20         | 19          | 18–20               |
| 6    | `kq_fma_gemv` `down q4` m=1, `quant_q8+mrow` GB/s                            | 46         | 46.7        | 45–49               |
| 6    | `kq_fma_gemv` `down q4` m=8, int8-mrow / kq_fma-mrow GB/s                    | 13.9 / 3.2 | 13.87 / 3.2 | 13.8–13.9 / 3.2–3.2 |
| 7    | `mmv_q4k_meta` Q4K 1024x2048, packed GB/s (first packed line)                | 14.6       | 13.1        | 12.1–14.6           |
| 8    | `attn_ktile_probe` reference `mean_us`                                       | 138.4      | 95.7        | 72.8–138.4          |
| 8    | `attn_ktile_probe` `w64` `mean_us`                                           | 135.6      | 92.9        | 69.3–135.6          |
| 8    | `attn_dsplit_probe` first complete `mean_us`                                 | 162.6      | 105.3       | 73.3–162.6          |

`small_m_bench` (item 5) reports 1–3 GB/s at 68–101 µs per m=1 GEMV. At those
sizes the time is dispatch latency, not bandwidth. Its first shape, the `qkv`
m=1 GEMV, took `native_q4k_rm2_reg`; the later sites' kernels are not
attributable from that bench.

## The int8 `kq_warp` GEMV is memory-bound on the Xe1 and the MX550 (2026-12-21)

`gemv.kq_warp_act = exp_int8` (the experimental `exp_native_gemv_kq_warp_i8_*`
builds of `native_gemv_kq_warp`) against `f32`, on the office-infr machine. The
runs below were made before the value and the kernels were renamed with the
`exp_` prefix, so their commands spell the value `int8`. The read: decode
`kq_warp` is memory-bound on both cards; the int8 build reads the same weight
bytes, and its `quant_q8` pass cancels the per-call gain.

**Per-call time and achieved bandwidth** (d0), against the DRAM plateau that
`llc::tests::llc_sweep` measures: 23 GB/s on the Xe1, 94 GB/s on the MX550.
Weight bytes are Q4_K 144 B and Q6_K 210 B per 256 weights. The qwen3 LM head
runs as `lin_vocab_out` in the f32 arm: 5731 to 6532 µs per call over the 128
token calls on the Xe1 (d0 and d4096), 1541 to 1561 µs on the MX550.

| Shape                           | Bytes       | Xe1 int8                  | Xe1 f32                   | MX550 int8               | MX550 f32                |
| ------------------------------- | ----------- | ------------------------- | ------------------------- | ------------------------ | ------------------------ |
| q6k 1024×151936 (qwen3 LM head) | 127,626,240 | 5800 µs, 22.0 GB/s (96%)  |                           | 1500 µs, 85.1 GB/s (91%) |                          |
| q4k 1024×6144 (qwen3)           | 3,538,944   | 157.1 µs, 22.5 GB/s (98%) | 164.7 µs, 21.5 GB/s (93%) | 44.0 µs, 80.4 GB/s (86%) | 45.5 µs, 77.8 GB/s (83%) |
| q4k 6912×1152 (gemma3)          | 4,478,976   | 216.5 µs, 20.7 GB/s (90%) | 254.9 µs, 17.6 GB/s (76%) | 58.1 µs, 77.1 GB/s (82%) | 60.3 µs, 74.3 GB/s (79%) |
| q6k 6912×1152 (gemma3)          | 6,531,840   | 430.8 µs, 15.2 GB/s (66%) | 379.8 µs, 17.2 GB/s (75%) | 78.2 µs, 83.5 GB/s (89%) | 81.7 µs, 79.9 GB/s (85%) |

**Device time over 128 tokens**, `kq_warp` plus the added `quant_q8`, int8 / f32
in ms, excluding the qwen3 LM head:

| Card  | gemma3 d0       | gemma3 d4096    | qwen3 d0        | qwen3 d4096     |
| ----- | --------------- | --------------- | --------------- | --------------- |
| Xe1   | 1217.9 / 1188.4 | 1214.4 / 1299.9 | 1663.9 / 1689.7 | 1728.1 / 1751.0 |
| MX550 | 283.2 / 281.1   | 296.6 / 320.6   | 507.9 / 494.4   | 521.7 / 555.7   |

`kq_warp`'s share of f32 decode device time:

- Xe1: gemma3 20.3% (d0) and 20.0% (d4096); qwen3 61.2% and 30.8%.
- MX550: gemma3 18.4% and 19.4%; qwen3 58.7% and 34.5%.

On the Xe1 the int8 Q6_K 6912×1152 build is 13% slower per call at d0, 430.8 µs
against 379.8 µs, and 2.6% slower at d4096, 428.7 µs against 417.7 µs, from one
profiled run per arm. An untested hypothesis, not a finding: Q6_K's 6-bit unpack
into packed int8 costs more ALU than the f32 FMA path on the Xe1, and that shape
is not saturating bandwidth.

**Method.** The binary is a pre-rename build whose kernel sources equal those of
the commit that added the `exp_native_gemv_kq_warp_*` kernels, apart from the
`exp_` rename and comment-only edits (the include's name and the kernel entry
names), the same tree the tolerance gate ran on. On the unsloth
`gemma-3-1b-it-Q4_K_M.gguf` and `Qwen3-0.6B-Q4_K_M.gguf`:
`INFR_PROF_OPS=1 INFR_PROF_OP_SHAPES=1 INFR_SEAM_NO_REPLAY=1 INFR_TUNE=gemv.kq_warp_act={int8|f32} infr --config /dev/null bench --dev {Vulkan0|Vulkan1} <model> -p 0 -n 128 -d {0|4096} -r 1 --ctx 5120`,
under `gatr perf`, starting once the 1-minute load was below 1, one profiled run
per arm. `Vulkan0` is the Intel RPL-U Xe1 (Mesa ANV), `Vulkan1` the NVIDIA MX550
(proprietary driver).

### Decode A/B (2026-12-21)

`INFR_TUNE=gemv.kq_warp_act={int8|f32} infr --config /dev/null bench --dev {Vulkan0|Vulkan1} <model> -p P -n N -d D -r 3 --ctx {34816 on Vulkan0 | 5120 on Vulkan1} --json`,
the unsloth `Qwen3-0.6B-Q4_K_M.gguf` and `Qwen3.5-0.8B-Q4_K_M.gguf`. ABBA per
cell, one pre-rename build whose kernel sources equal those of the commit that
added the `exp_native_gemv_kq_warp_*` kernels, apart from the `exp_` rename and
comment-only edits (the include's name and the kernel entry names), on an
earlier base than the build the tolerance gate and the profile ran on, A =
`int8`, B = `f32`, under `gatr perf`, each run started at a 1-minute load below
1 (0.08 to 0.92 across the runs). Each figure is the mean of the two cells of an
arm; the spread columns are (max - min) / mean of those two cells. The MX550 16k
and 32k cells were not run (context).

| Device          | Model        | Shape       | int8 t/s | f32 t/s | int8 vs f32 | int8 spread | f32 spread |
| --------------- | ------------ | ----------- | -------- | ------- | ----------- | ----------- | ---------- |
| Vulkan0 (Xe1)   | Qwen3-0.6B   | tg128 d0    | 47.28    | 47.47   | -0.4%       | 0.4%        | 0.8%       |
| Vulkan0 (Xe1)   | Qwen3-0.6B   | tg64 d16384 | 9.06     | 9.11    | -0.5%       | 1.0%        | 0.1%       |
| Vulkan0 (Xe1)   | Qwen3-0.6B   | tg64 d32768 | 4.97     | 4.97    | +0.0%       | 0.0%        | 0.0%       |
| Vulkan0 (Xe1)   | Qwen3-0.6B   | pp512 d0    | 984.33   | 983.89  | +0.0%       | 0.7%        | 0.5%       |
| Vulkan0 (Xe1)   | Qwen3.5-0.8B | tg128 d0    | 29.78    | 29.41   | +1.3%       | 1.4%        | 0.2%       |
| Vulkan0 (Xe1)   | Qwen3.5-0.8B | tg64 d16384 | 22.61    | 22.55   | +0.2%       | 0.0%        | 0.2%       |
| Vulkan0 (Xe1)   | Qwen3.5-0.8B | tg64 d32768 | 19.28    | 19.30   | -0.1%       | 0.3%        | 0.2%       |
| Vulkan0 (Xe1)   | Qwen3.5-0.8B | pp512 d0    | 766.42   | 768.00  | -0.2%       | 0.8%        | 0.0%       |
| Vulkan1 (MX550) | Qwen3-0.6B   | tg128 d0    | 149.89   | 151.82  | -1.3%       | 1.0%        | 0.4%       |
| Vulkan1 (MX550) | Qwen3-0.6B   | tg64 d4096  | 84.78    | 85.52   | -0.9%       | 0.1%        | 0.2%       |
| Vulkan1 (MX550) | Qwen3-0.6B   | pp512 d0    | 2755.15  | 2752.14 | +0.1%       | 0.7%        | 0.8%       |
| Vulkan1 (MX550) | Qwen3.5-0.8B | tg128 d0    | 114.98   | 114.08  | +0.8%       | 0.0%        | 0.3%       |
| Vulkan1 (MX550) | Qwen3.5-0.8B | tg64 d4096  | 100.50   | 99.16   | +1.4%       | 1.6%        | 0.1%       |
| Vulkan1 (MX550) | Qwen3.5-0.8B | pp512 d0    | 1632.57  | 1631.03 | +0.1%       | 0.0%        | 0.2%       |

Decode differs by -1.3% to +1.4%; prefill by -0.2% to +0.1%.

## Fused decode RMSNorm + Q8 quantize (2026-12-24)

`rmsnorm_q8` (256 threads) and `rmsnorm_wide_q8` (1024 threads) fuse `quant_q8`
into decode `Op::RmsNorm` (`m == 1`, `dim % 32 == 0`) when the immediately
following live, non-fused `Op::Linear` consumes `Q8_TAGS_DECODE` (`"mmv"`). Both
builds still write `y` (f32) alongside `(qa, dact, sact)` using the exact
`quant_q8` math (`exact_div`, `roundEven`, `subgroupMax`, `subgroupAdd`),
verified bit-for-bit on `Vulkan0` (RX 7900 XTX) and `Vulkan1` (Raphael iGPU)
across `dim = 1024, 2048, 4096` (`rmsnorm_q8_parity`) and along full model runs
(`gpu_op_tap`, 0.000e0 emulation RMS on all 3596 int8 Linears).

Measured on `main` at `1fd82603` plus this change, release build, RADV (RX 7900
XTX `Vulkan0` and Raphael iGPU `Vulkan1`), under `gatr perf`, ABBA (`false` /
`true` / `true` / `false`), unsloth `Q4_K_M` models, default llama-bench
workload (`infr bench MODEL --dev VulkanN -p 0 -n N -d D -r R --json`).

Dispatch and barrier counts (`INFR_PROF_OPS=1 INFR_SEAM_REPLAY=0` and
`INFR_PROF_STAGES=1` on replay, `Vulkan0`, `-p 0 -n 16 -r 1`):

- **Qwen3-0.6B (`dim = 1024`):** 482 to 425 dispatches/token (−57), 371 to 314
  barriers/token (−57), `quant_q8` 112 to 56/token.
- **Qwen3-8B (`dim = 4096`, with `fuse_q8_max_dim = 4096`):** 618 to 545
  dispatches/token (−73), `quant_q8` 144 to 72/token.

ABBA throughput (means of the two arms in t/s):

| Device        | Model      | Shape       | Config                               | Off t/s | On t/s | Change |
| ------------- | ---------- | ----------- | ------------------------------------ | ------: | -----: | -----: |
| Vulkan0 (XTX) | Qwen3-0.6B | tg128 d0    | `rmsnorm_wide_q8` (1024 th, 1 iter)  |  677.66 | 691.68 |  +2.1% |
| Vulkan0 (XTX) | Qwen3-0.6B | tg64 d16384 | `rmsnorm_wide_q8` (1024 th, 1 iter)  |  282.47 | 283.40 |  +0.3% |
| Vulkan1 (iGP) | Qwen3-0.6B | tg128 d0    | `rmsnorm_wide_q8` (1024 th, 1 iter)  |   85.10 |  85.08 |  +0.0% |
| Vulkan0 (XTX) | Qwen3-0.6B | tg128 d0    | `rmsnorm_q8` (256 th, 4 iters)       |  675.19 | 633.34 |  −6.2% |
| Vulkan0 (XTX) | Qwen3-1.7B | tg128 d0    | `rmsnorm_wide_q8` (1024 th, 2 iters) |  435.07 | 418.36 |  −3.8% |
| Vulkan0 (XTX) | Qwen3-8B   | tg128 d0    | `rmsnorm_wide_q8` (1024 th, 4 iters) |  145.84 | 139.92 |  −4.1% |

**`rmsnorm.fuse_q8_max_dim` stays `1024` until `Vulkan1` is measured
(2026-12-26):** with the original single-workgroup pass 2, each iteration ran
two software `exact_div` calls per subgroup (~1.2 µs of serial ALU latency), so
past `dim = 1024` the loop lost to standalone `quant_q8` spreading 8–16
workgroups across WGPs in parallel (1.6 µs on Qwen3-8B vs 4.9 µs added inside
`rmsnorm_wide_q8`), which is why the default was `1024`. Only the `-DWIDE -DQ8`
builds now shard pass 2 across one workgroup per 1024-element shard, for
non-aliased inputs, so each subgroup runs `exact_div` once at any width while
every shard recomputes the identical full-row pass 1 for a bit-identical scale;
at `dim <= 1024`, `split == 1`, so the wide build stays safe; past `dim = 1024`,
aliased decode inputs stay unfused in the adapter (direct `Recorder` callers
fall back to the non-wide single-workgroup build, and non-wide builds always run
single-workgroup). Vulkan0 bit-identity parity passed (`rmsnorm_q8_parity` 3/3,
`add_rmsnorm_parity` 2/2 across 1024, 1536, 2048, 4096, 8192), and a targeted
Vulkan0 ABBA run on RADV Mesa 26.3.3 at base `1a62b739c`
(`INFR_DEV=Vulkan0 INFR_TUNE=rmsnorm.fuse_q8_max_dim={1024,8192} infr bench <model> -p 0 -n 128 -r 3`,
`tg128@d0`, 3 reps, ABBA) measured Qwen3-8B Q4_K_M 148.85 -> 149.15 t/s (+0.2%,
eliminating the earlier -4.1% regression) and Qwen3-30B-A3B Q4_K_M 217.75 ->
218.00 t/s (+0.1%, eliminating the earlier -3.8% regression). The default stays
`1024` until `Vulkan1` (iGPU) parity and ABBA are measured; see
[`docs/backlog/int8-quantize-fusion.md`](../backlog/int8-quantize-fusion.md).

**`Vulkan1` parity + `rmsnorm.fuse_q8_max_dim` ABBA and multi-row (`m > 1`)
`-DQ8` ABBA (2026-12-30):** `rmsnorm.fuse_q8_max_dim` was raised to `8192` in
`601b33682`. Measured at `8029faeb8` (release build, RADV Mesa `26.3.3-arch1.1`,
unsloth `Q4_K_M`, `gatr perf`, ABBA):

- **`Vulkan1` (Ryzen 9 9950X3D Raphael iGPU) bit-identity parity:**
  `rmsnorm_q8_parity` (4/4 passed) and `add_rmsnorm_parity` (2/2 passed) passed
  under `gatr job --size large --gpu`.
- **`Vulkan1` `rmsnorm.fuse_q8_max_dim` (`1024` vs `8192`, `-r 3`):**

  | Model      | Shape    | 1024 mean t/s | 8192 mean t/s | Change |
  | ---------- | -------- | ------------: | ------------: | -----: |
  | Qwen3-1.7B | pp16 d0  |        149.50 |        150.06 |  +0.4% |
  | Qwen3-1.7B | tg128 d0 |         30.27 |         30.29 |  +0.1% |
  | Qwen3-8B   | pp16 d0  |         22.98 |         23.07 |  +0.4% |
  | Qwen3-8B   | tg64 d0  |          6.12 |          6.11 |  −0.2% |

- **`rmsnorm.fuse_q8` (`false` vs `true`) across `pp16`, `pp64`, `pp512`, and
  `tg128` (`Vulkan0` `-r 5`, `Vulkan1` `-r 3`):**

  | Device        | Model      | Shape    |  Off t/s |   On t/s | Change | Consumer / kernel note                                          |
  | ------------- | ---------- | -------- | -------: | -------: | -----: | --------------------------------------------------------------- |
  | Vulkan0 (XTX) | Qwen3-0.6B | pp16 d0  |  3966.82 |  3889.03 |  −2.0% | `rmsnorm_q8` (256 th) + `silu_mul_fused_q8` (`native_mmv_mrow`) |
  | Vulkan0 (XTX) | Qwen3-0.6B | pp64 d0  | 12543.71 | 12575.25 |  +0.3% | Float `native_gemm_warp`; `rmsnorm.fuse_q8` inactive            |
  | Vulkan0 (XTX) | Qwen3-0.6B | pp512 d0 | 39376.02 | 39586.54 |  +0.5% | Float `native_gemm_warp`; `rmsnorm.fuse_q8` inactive            |
  | Vulkan0 (XTX) | Qwen3-0.6B | tg128 d0 |   754.14 |   751.68 |  −0.3% | Unfused `rmsnorm` + `quant_q8` (`dc5aa46d4` skips `dim = 1024`) |
  | Vulkan0 (XTX) | Qwen3-1.7B | pp16 d0  |  2833.97 |  2807.61 |  −0.9% | `rmsnorm_q8` (256 th) + `silu_mul_fused_q8` (`native_mmv_mrow`) |
  | Vulkan0 (XTX) | Qwen3-1.7B | pp64 d0  |  8342.60 |  8124.56 |  −2.6% | Float `native_gemm_warp` (`INFR_PROF_OPS=1` same ops)           |
  | Vulkan0 (XTX) | Qwen3-1.7B | pp512 d0 | 15936.20 | 16091.23 |  +1.0% | Float `native_gemm_warp`; `rmsnorm.fuse_q8` inactive            |
  | Vulkan0 (XTX) | Qwen3-1.7B | tg128 d0 |   456.38 |   464.36 |  +1.7% | Sharded `rmsnorm_wide_q8` (1024 th)                             |
  | Vulkan0 (XTX) | Qwen3-8B   | pp16 d0  |  1127.48 |  1097.37 |  −2.7% | `rmsnorm_q8` (256 th, 16 `exact_div` iters/row)                 |
  | Vulkan0 (XTX) | Qwen3-8B   | pp64 d0  |  3111.52 |  3103.20 |  −0.3% | Float `native_gemm_warp`; `rmsnorm.fuse_q8` inactive            |
  | Vulkan0 (XTX) | Qwen3-8B   | pp512 d0 |  4069.79 |  4074.09 |  +0.1% | Float `native_gemm_warp`; `rmsnorm.fuse_q8` inactive            |
  | Vulkan0 (XTX) | Qwen3-8B   | tg128 d0 |   148.91 |   150.35 |  +1.0% | Sharded `rmsnorm_wide_q8` (1024 th)                             |
  | Vulkan1 (iGP) | Qwen3-1.7B | pp16 d0  |   149.81 |   150.19 |  +0.3% | `rmsnorm_q8` (`m = 16`)                                         |
  | Vulkan1 (iGP) | Qwen3-1.7B | pp64 d0  |   229.75 |   230.78 |  +0.4% | `rmsnorm_q8` + `silu_mul_fused_q8` (`native_gemm_mmq`)          |
  | Vulkan1 (iGP) | Qwen3-1.7B | pp512 d0 |   247.00 |   248.62 |  +0.7% | `rmsnorm_q8` + `silu_mul_fused_q8` (`native_gemm_mmq`)          |
  | Vulkan1 (iGP) | Qwen3-1.7B | tg128 d0 |    30.17 |    30.19 |  +0.1% | Sharded `rmsnorm_wide_q8` (1024 th)                             |

  `INFR_PROF_OPS=1` on `Vulkan0` confirms: (1) at `pp64` and `pp512`, RDNA3 uses
  float `native_gemm_warp` so `rmsnorm` and `silu_mul_fused` run unfused; (2) at
  `pp16` (`native_mmv_mrow`), `rmsnorm_q8` uses the non-wide 256-thread
  single-workgroup-per-row kernel (1.06 ms across 72 dispatches on `Qwen3-8B` vs
  0.57 ms `rmsnorm` + 0.11 ms extra `quant_q8`), so multi-row `rmsnorm_q8` on 96
  CUs pays the same serial `exact_div` loop latency that sharding fixed for
  `m == 1` `rmsnorm_wide_q8`. On 2-CU `Vulkan1` (`native_gemm_mmq` at `pp64` and
  `pp512`), `rmsnorm.fuse_q8` gains +0.3% to +0.7% across `pp16`/`pp64`/`pp512`.

- **`rmsnorm.fuse_q8_max_rows` (`max` vs `1`) ABBA on `Vulkan0` (RX 7900 XTX,
  RADV Mesa `26.3.3-arch1.1`, `gatr perf`, load 7.55 to 5.90, `-r 5`):**
  `radv-rdna3-rmsnorm-fuse-q8-max-rows` caps discrete RDNA3 under RADV at `1` so
  single-row decode keeps sharded `rmsnorm_wide_q8` while multi-row prefill
  (`pp2`..`pp16`) runs unfused `rmsnorm` + `quant_q8` (`INFR_PROF_OPS=1` on
  `Qwen3-1.7B` `pp16`: 56 `rmsnorm_q8` 777.1 µs + 28 `quant_q8` 111.3 µs = 888.4
  µs vs 56 `rmsnorm` 340.2 µs + 84 `quant_q8` 229.3 µs = 569.5 µs). The generic
  default stays `max` so 2-CU `Vulkan1` keeps its +0.3% to +0.7% multi-row win.

  | Model      | Shape    | `max` mean t/s | `1` mean t/s | Change |
  | ---------- | -------- | -------------: | -----------: | -----: |
  | Qwen3-0.6B | pp2 d0   |         824.19 |       864.95 | +4.95% |
  | Qwen3-0.6B | pp4 d0   |        1597.93 |      1677.16 | +4.96% |
  | Qwen3-0.6B | pp8 d0   |        2745.77 |      2924.74 | +6.52% |
  | Qwen3-0.6B | pp16 d0  |        3807.39 |      4024.70 | +5.71% |
  | Qwen3-1.7B | pp2 d0   |         587.16 |       636.85 | +8.46% |
  | Qwen3-1.7B | pp4 d0   |        1040.31 |      1139.88 | +9.57% |
  | Qwen3-1.7B | pp8 d0   |        1856.54 |      1922.88 | +3.57% |
  | Qwen3-1.7B | pp16 d0  |        2854.83 |      2952.45 | +3.42% |
  | Qwen3-1.7B | tg128 d0 |         467.22 |       462.66 | −0.97% |
  | Qwen3-8B   | pp2 d0   |         238.72 |       256.93 | +7.62% |
  | Qwen3-8B   | pp4 d0   |         460.98 |       486.25 | +5.48% |
  | Qwen3-8B   | pp8 d0   |         786.72 |       818.70 | +4.07% |
  | Qwen3-8B   | pp16 d0  |        1105.46 |      1126.68 | +1.92% |
  | Qwen3-8B   | tg128 d0 |         149.76 |       150.26 | +0.33% |

  (`tg128` dispatches the identical sharded `rmsnorm_wide_q8` kernel in both
  arms; the −0.97% / +0.33% delta is run-to-run variance.)

## Producer-Q8 fusion and 64-lane RoPE on RX 7900 XTX (2026-12-25)

The Vulkan decode producers that write the next `Linear`'s int8 blocks
themselves (their outputs and int8 blocks/scales verified bit-identical to
separate producer + `quant_q8` on the RX 7900 XTX, and int8 blocks/scales on the
Raphael iGPU): `rmsnorm_q8` / `rmsnorm_wide_q8` (`39b73ec9`; `rmsnorm.fuse_q8`,
default `true`, and `rmsnorm.fuse_q8_max_dim`, default `8192` since
`601b33682`), `silu_mul_q8`, `silu_mul_fused_q8`, `gelu_mul_fused_q8`
(`4d9416aa`), `attn_combine_q8`, `attn_combine_live_q8` (`c227d836`),
`rmsnorm_gate_q8`, `hadamard_q8` and the pre-norm `add_rmsnorm_q8`.
`rmsnorm_add` (`rmsnorm.comp -DADD`) has no `-DQ8` build: emitting the blocks of
the updated `dst` is bit-identical to `quant_q8(dst)`, but no graph puts a
decode `Op::Linear` right after `Op::RmsNormAdd`.

Measured at `5be63609` on RX 7900 XTX (`Vulkan0`, RADV Mesa `26.3.3`), release
build, default llama-bench workload (`-r 5`):

- **Qwen3-0.6B `Q4_K_M`, `tg128@d0`:** **757.4 t/s** (756.2–758.3, spread 0.3%)
  after fusing `quant_q8` into `rmsnorm_wide_q8` (`39b73ec9`),
  `silu_mul_fused_q8` (`4d9416aa`), and `attn_combine_live_q8` (`c227d836`), up
  from the 666.1 t/s baseline and ahead of `llama.cpp`'s 746 t/s.
- **ERNIE-4.5-0.3B-PT `F16`, `tg128@d0`:** **811.4 t/s** (809.8–812.9, spread
  0.4%) after the 64-lane `rope.comp` workgroup-per-head rewrite (`91d6edcf`),
  up from 681.4 t/s after the multi-row F16 GEMV and 365.4 t/s baseline, ahead
  of `llama.cpp`'s 719.4 t/s.

### Declined: dynamic single-split `attn_combine_live` skip in decode replay

Prefill skips `attn_flash_combine` when `n_splits == 1` (`111d976c`). Extending
that skip to decode replay via `dispatch_indirect(0)` was declined:

- Static decode already routes `n_chunks == 1` to `attn_kv` with no combine
  pass.
- Under replay, `lv == 1` only holds at very shallow depth (`kv <= 16..64`), and
  an indirect-zero dispatch still pays barrier and indirect-launch overhead.
- Writing final output directly from `attn_decode` risks pushing it past its
  96-VGPR 16-wave occupancy ceiling and conflicts with `attn_combine_live_q8`
  fusing the following `quant_q8`.

## Decode attention split-K chunk floor

> **Since this was written** the floor is the tuning parameter
> `attn_split.decode_min_chunk` (`infr tune show`): 16 on a discrete device in
> the slow class, which is the card measured below, and 64 on every other
> device. The floor decides the chunk of every span under 32 times its value, so
> 16 changes decode up to 2047 keys of context (not 511). What 16 does on an RX
> 7900 XTX and on a Ryzen integrated GPU is in
> [`kernel-tuning/gemv.md`](../kernel-tuning/gemv.md#gemvkq_fma) and
> `docs/perf/devices/rx7900xtx-amdwin.md` and
> `docs/perf/devices/raphael-amdwin-ddr5-6000-64gb.md`; the open decision on the
> XTX's floor is
> [`rx580-pr-parameters-open`](../backlog/rx580-pr-parameters-open.md).

Decode attention is split-K: each `(row, head)`'s key range is cut into chunks,
one workgroup per chunk, then `attn_combine` merges the partials. The chunk is
`max(span/32, floor)`, where the floor is the policy's `min_chunk` — and the
glue that lets a record-once tape serve every depth: the chunk is baked from the
cache _capacity_, and each token re-derives it from the live `kv_len`.

That floor was 64 keys for every row count. At `rows == 1` it is wrong: kv below
512 is a couple of chunks, so the split pass launched `nh * 2` workgroups — 16
on an 8-head model — and each one walked a 64-key serial chain. On Polaris a
decode attention dispatch then cost ~45 us at kv 81 _and_ at kv 529, i.e. the
cost was independent of how much work it had.

Decode rows use a floor of 16 (`crate::attn_chunk::static_chunk`) instead of
`ATTN_SPLIT`'s 64: 110-ish keys is now ~7 chunks/head instead of 2. `span/32`
takes over at 512 keys where it used to at 2048, so decode is byte-identical
only from 2048 keys up; between 512 and 2047 the chunk is `span/32`, 16 to 63
keys, where it was 64. The combine's shared `wexp[1024]` cap still bounds the
count.

The floor moved out of the shaders too: `attn_live.comp`, `attn_decode.comp` and
`attn_partial.comp`'s `SELF_CHUNK` arms now take it from the baked push constant
(`max(pc.chunk, min(max(span/32, 1u), 512u))`) instead of a literal `64u`. The
outer `max` has to stay: past `512 * ATTN_MAX_CHUNKS` rows the baked chunk
exceeds 512, and the scratch is sized from it, so clamping the chunk to 512
there would dispatch more chunks than `n_chunks` allows for.

**Measured (PR 105, RX 580, RADV POLARIS10):** `gemma-4-E4B-it-qat-UD-Q4_K_XL`,
decode 24 tokens at depth, ctx 8192, three processes each, empty config
(`infr bench "$M" -p 0 -n 24 -d $d -r 1 --ctx 8192 --dev Vulkan0 --config <empty.toml> --json`):

| depth | before (tok/s) | after (tok/s) |
| ----: | -------------: | ------------: |
|    16 |          39.24 |         45.74 |
|    64 |          44.18 |         45.28 |
|   128 |          43.90 |         44.83 |
|   512 |          43.09 |         43.50 |
|  2048 |          40.73 |         41.45 |

Per-op, static path (`INFR_PROF_OPS=1 INFR_SEAM_NO_REPLAY=1`), attention only:

| depth |                            before |                                    after |
| ----: | --------------------------------: | ---------------------------------------: |
|    16 | scalar `attn_kv_bda`, 112 us x 42 | 12.8 us x 35 + 15.2 us x 7 + 5.4 us x 42 |
|    64 |        42.9 us x 35 + 51.8 us x 7 |               14.5 us x 35 + 16.9 us x 7 |
|   128 |        43.5 us x 35 + 52.6 us x 7 |               14.6 us x 35 + 17.7 us x 7 |
|   512 |        42.0 us x 35 + 52.9 us x 7 |               17.3 us x 35 + 23.3 us x 7 |

The static path's attention drops ~3x, and at depth 16 it also stops falling
back to the scalar kernel (+16.6% decode). From 2048 keys up nothing changes.
`attn_decode_parity` (since replaced by
`attn_decode_builds_match_their_emulation`) passed bitwise (`f32::to_bits`) on
both legs (static push-constant and record-once replay).

**What this did not fix:** per dispatch, decode attention is still ~14 us for kv
< 200 — far more than the bytes justify. The kernel's cost is flat in `kv` up to
~512 and only then starts to track work, so the next lever there is per-dispatch
fixed cost, not parallelism. Workgroup count (16 vs 80), chunk size alone
(tested at 64), and the combine (5–10 us) all looked fine and were ruled out.

## Attention at decode depth

Measured 2026-08-02 on Qwen3-30B-A3B Q4_K_M, RX 7900 XTX; driver not stated in
the source.

- **GQA head-grouping**, one workgroup per (KV-head, chunk) covering all
  `g = nh/nkv` query heads: 329 µs against 177 µs, 1.87× slower. At matched
  parallelism 359 µs, with `attn_combine` 24.5 → 146 µs on the 8× larger `pacc`;
  chunk 256 on the ungrouped kernel took 314 µs.
- **The LDS-staged K-tile**: 382 µs against the shipped 184 µs at d32768, 2.7×
  slower. Time is monotone in LDS budget: 34 KB → 687 µs, 17 KB → 494 µs, 9 KB →
  382 µs.
- **`INFR_ATTN_HD_SPEC=0`** is a diagnostic, not a bitwise A/B: −4.2% at d4096
  and −11.7% at d32768. It deletes the specialized arm for the general
  runtime-`hd4` loop — a different summation order — and on Qwen3.5-9B the
  output stays coherent and correct while splitting from the shipped text at
  generated byte 302 of 396, where shipped and `INFR_NO_ATTN_DECODE` are
  byte-equal. Verified BY KERNEL NAME that both the static and replay gates
  honour it.

Recorded 2026-08-02, with the timings above: why both designs were declined, and
what llama.cpp's decode attention does instead.

**Two designs are DECLINED — do not re-try either as written.** Both reached
agreement with the reference (GQA bit-identically, the k-tile to 9.6e-7), so
they were correct, just slower:

- **GQA head-grouping**, one workgroup per (KV-head, chunk) covering all
  `g = nh/nkv` query heads: cuts K/V traffic 8× (537 → 67 MB per layer-token)
  and measures 1.87× slower (the timings are above). Grouping serializes 8
  cross-lane reductions into one wave that previously ran on 8 CUs; the re-read
  it eliminates was nearly free out of Infinity Cache. Not starvation either:
  the matched-parallelism re-run and the smaller-chunk comparison are above,
  with `attn_combine` going 24.5 → 146 µs on the 8× larger `pacc`. So neither
  traffic nor occupancy is the lever. Reverted; the tree is unchanged. **That
  verdict holds only while a layer's K/V fits the last-level cache** (67 MB a
  layer there, against 96 MB of Infinity Cache). Past it the repeated loads
  reach memory: Qwen3-8B (134 MB a layer at d32768) gained 24% from grouping on
  the same card, with each head's arithmetic kept so the output is
  bit-identical; it is the tuning parameter `attn_split.decode_gqa_heads`
  ([`decode-gqa-left`](../backlog/decode-gqa-left.md),
  [`vulkan-long-context.md`](vulkan-long-context.md), and "Decode attention with
  GQA groups" above).
- **The LDS-staged K-tile** — the design the recorder's `attn_kv_split_impl`
  comment names ("per-thread full dots, no cross-lane reductions, which is how
  llama.cpp wins that cell"). Best of four configs is slower than the shipped
  kernel; the timings and the LDS-budget ladder are above. Not an implementation
  miss: the ISA shows **0 cross-lane ops** against `attn_partial_bda`'s 54, so
  the reduction really is gone — the LDS transpose that buys its removal costs
  more than the reduction saved, because the K tile has ZERO data reuse (every
  byte written once, read once) and time is monotone in LDS budget. Survives
  unwired as `tests/attn_ktile_probe.rs` + `shaders/attn_ktile.comp` because it
  is the measurement rig for the next attempt.

**What the oracle actually does**, read rather than guessed (`ggml-vulkan.cpp`,
`get_fa_tuning_params_scalar`, our shape on RDNA3): `path = FA_SCALAR` — coopmat
is **deliberately avoided at decode** ("scalar is faster than coopmat when
N==1"), which kills the matrix-core / `gqa_ratio` idea the backlog's
[`decode-at-depth-workgroup-width`](../backlog/decode-at-depth-workgroup-width.md)
once proposed; `shmem_staging = 0` on AMD, independently corroborating the
k-tile negative; `block_rows = 1`, `block_cols = 64`, `workgroup_size = 128`;
and **`d_split = 8`** — the width of the group that cooperates on one key's dot,
the one parameter none of the experiments varied.

Measured 2026-08-02 on the RX 7900 XTX under RADV (the source cites
`RADV_DEBUG=shaderstats`):

**The `d_split` sweep** (`shaders/attn_partial_dsplit.comp`,
`tests/attn_dsplit_probe.rs`) produced two SEPARABLE findings, and the `w=32`
control is what separates them:

1. **Specialization is free 6–9% at every depth with no algorithmic change** —
   `w=32` reproduces the shipped mapping exactly yet beats it, because a
   decode-only copy allocates **96 VGPRs against 120** with zero spills either
   way, so more waves fit per SIMD. This is what slices 3a/3b shipped.
2. **Narrow width wins only where workgroup parallelism is short**, monotone in
   workgroup COUNT rather than depth: 512 wg → best 2.01×, 1024 wg → 1.46×, 2048
   wg → every width loses. At depth the kernel is already at ~3.0 TB/s
   (Infinity-Cache rate) and splitting a wave's contiguous 512-byte K read into
   `32/w` segments costs more than the shallower reduction saves. So llama.cpp's
   `d_split = 8` is right for ITS configuration, not universally, and **the
   original
   [`decode-at-depth-workgroup-width`](../backlog/decode-at-depth-workgroup-width.md)
   target (d32768) remains a negative**.

Why the `attn_decode` gains differ by model is in
[`vulkan-long-context.md`](vulkan-long-context.md), "Why the `attn_decode` gains
are model-shaped".

## Reverted `Q2_0`/`PQ2_0` decode and small-m prefill experiments (2026-12-18)

Measured on `5d113811` under `gatr perf` (ABBA, `-r 3`, `Ternary-Bonsai-1.7B`
`Q2_0_g64`) on NVIDIA MX550 (`Vulkan1`) and Intel Xe1 (`Vulkan0`, Mesa ANV
26.3.1-arch1.3) and reverted:

- **`native_mmv_q2_warp.comp` conditional BDA load (`(!odd && sub_off != 0u)`)
  and `-DNO_SHARED`:** flat on MX550 (`tg128` `127.80 -> 127.30` `-0.4%`,
  `tg64@2k` `95.82 -> 96.09` `+0.3%`, `tg256@2k` `93.71 -> 93.81` `+0.1%`) and
  regressed Intel Xe1 (`tg128` `39.51 -> 38.53` `-2.5%`, `tg64@4k`
  `21.64 -> 21.27` `-1.7%`).
- **`mmv_mrow.q2_warp_max_m` (routing ordinary `m = 2..16` `Q2_0`/`PQ2_0`
  prefills to `native_mmv_q2_warp_mrow`):** lost on every MX550 cell (`pp2@d0`
  `242.36 -> 198.34` `-18.2%`, `pp4@d0` `334.25 -> 262.23` `-21.5%`, `pp8@d0`
  `370.11 -> 283.00` `-23.5%`, `pp16@d0` `314.08 -> 298.49` `-5.0%`,
  `pp4/8/16@d2048` `-16.1% / -16.2% / -3.8%`) and on Xe1 for `m >= 4` (`pp4@d0`
  `66.03 -> 65.62` `-0.6%`, `pp8@d0` `100.09 -> 94.08` `-6.0%`, `pp16@d0`
  `181.42 -> 100.31` `-44.7%`, `pp4@d4096` `43.01 -> 42.50` `-1.2%`, `pp8@d8192`
  `43.82 -> 42.84` `-2.2%`; only `pp2@d0` `54.14 -> 55.38` `+2.3%`).

## `native_mmv_q2_warp` `sum_a` / `-DK16` 64-elem and `radv-rdna3-mmv-q2-warp` (2026-12-30)

Measured on RX 7900 XTX (`Vulkan0`, RADV Mesa `26.3.3-arch1.1`), release build,
under `gatr perf` (ABBA, `-r 5` on 2B/1.7B d0 and `-r 3` on 27B / d4k):

- **1-lane-per-64-elem across `nr2` (32 K-lanes × 64 elems) regressed** due to
  VGPR pressure (`NR = 2` holding four `uvec4` activations plus two `uvec4`
  weight fetches live) and halving K-loop iterations on `in_f = 2048`:
  `Ternary-Bonsai-2-2B-Q2_0` `tg128@d0` `632.93 -> 591.81 t/s` (`−6.5%`),
  `tg64@d4k` `585.64 -> 551.77 t/s` (`−5.8%`), `2-2B-PQ2_0` `tg128@d0`
  `634.20 -> 599.03 t/s` (`−5.5%`).
- **Keeping `nr2` at 1-lane-per-32-elem with precomputed `sum_a`
  (`mmv_unpack_q2_u` omitting the per-byte `(q - 1)` bias ops) and moving only
  `-DK16` (16 K-lanes × 64 elems = 1024 elems/step) to branchless `NW4` + `NW`
  loads + `sum_a`** won every cell:
  - `nr2` before -> after (`sum_a`): `2-2B-Q2_0` `tg128@d0` `632.66 -> 641.41`
    (`+1.4%`), `tg64@d4k` `584.05 -> 588.94` (`+0.8%`); `2-2B-PQ2_0` `tg128@d0`
    `632.73 -> 642.19` (`+1.5%`); `27B-PQ2_0` `tg128@d0` `80.21 -> 81.27`
    (`+1.3%`), `tg64@d4k` `76.99 -> 78.12` (`+1.5%`).
  - `k16_nr1` before -> after (64-elem `NW4` + `sum_a`): `2-2B-Q2_0` `tg128@d0`
    `624.15 -> 635.71` (`+1.9%`), `27B-PQ2_0` `tg128@d0` `78.71 -> 81.16`
    (`+3.1%`).
- **Enabling `mmv_mw.q2_warp = "nr2"` on discrete RDNA3 RADV
  (`radv-rdna3-mmv-q2-warp`), ABBA `off` -> `nr2`:**

  | Model                      | Shape    | `off` t/s | `nr2` t/s | Change |
  | -------------------------- | -------- | --------: | --------: | -----: |
  | Ternary-Bonsai-2-2B Q2_0   | tg128@d0 |    584.62 |    643.13 | +10.0% |
  | Ternary-Bonsai-2-2B Q2_0   | tg64@d4k |    541.97 |    588.55 |  +8.6% |
  | Ternary-Bonsai-2-2B PQ2_0  | tg128@d0 |    593.09 |    641.52 |  +8.2% |
  | Ternary-Bonsai-2.5-27B PQ2 | tg128@d0 |     75.98 |     80.68 |  +6.2% |
  | Ternary-Bonsai-2.5-27B PQ2 | tg64@d4k |     73.50 |     77.69 |  +5.7% |
  | Ternary-Bonsai-2-2B PTQ1_0 | tg128@d0 |    545.23 |    572.14 |  +4.9% |
  | Bonsai-1.7B Q1_0           | tg128@d0 |    704.85 |    820.97 | +16.5% |

- **`native_gemm_i8cm_pq2_0_{l,m}` on RDNA3 RADV (declined):** ABBA `pp512@d0`
  (`-r 3`) comparing `native_gemm_warp_pq2_0` (`gemm_i8cm_kq.enabled=false`) vs
  `native_gemm_i8cm_pq2_0_{l,m}` (`true`, confirmed via `INFR_PROF_OPS=1`):
  `Ternary-Bonsai-2-2B-PQ2_0` `14,628.69 -> 13,409.57 t/s` (`−8.3%`),
  `Ternary-Bonsai-2.5-27B-PQ2_0` `1,150.40 -> 1,000.44 t/s` (`−13.0%`).
