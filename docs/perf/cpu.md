# CPU backend performance

Findings and results for the `infr-cpu` reference backend, from the CPU perf
review. The worklist it carried has landed; remaining open CPU items are under
[CPU in the backlog](../backlog/README.md#cpu).

## Results snapshot

Landed so far (bit-identical unless noted; precision-flip slices
coherence-checked token-identical to the independent Vulkan int8 path before
acceptance):

| Slice                                    | Model / quant               | Decode                  | Prefill (pp512)              |
| ---------------------------------------- | --------------------------- | ----------------------- | ---------------------------- |
| conv1d parallel (`ac9c228`)              | Qwen3.5-9B Q4_K_M           | —                       | flat (GEMM-bound)            |
| mmap madvise (`5ed932a`)                 | Qwen3.5-9B Q4_K_M           | neutral                 | neutral                      |
| DeltaNet head-parallel (`9595bf3`)       | Qwen3.5-9B Q4_K_M           | flat                    | 67→110 t/s (+63%)            |
| native int8 **Q4_0** (`6e7decd`)         | Qwen3-0.6B Q4_0             | +142% (2.4×)            | +239% (3.4×)                 |
| native int8 **IQ4_XS** (`304dd42`)       | Qwen3-0.6B IQ4_XS           | +156% (2.6×)            | +320% (4.2×)                 |
| native int8 **Q2_K** (`1e90613`)         | Qwen3-0.6B Q2_K             | +29%                    | +71%                         |
| native int8 **Q3_K** (`d559984`)         | Qwen3-0.6B Q3_K_M           | +185% (2.9×)            | +199% (3.0×)                 |
| native int8 **Q4_1** (`f4738a1`)         | Qwen3-0.6B Q4_1             | +138% (2.4×)            | +243% (3.4×)                 |
| native int8 **IQ4_NL** (`0ef8366`)       | Qwen3-0.6B IQ4_NL           | +47%                    | +253% (3.5×)                 |
| 16-wide AVX-512F F16 (`34f67f38a`, tol.) | ERNIE-4.5-0.3B-PT F16       | 81.2→82.9 t/s (+2.1%)   | 866.5→1,190.7 t/s (+37.4%)   |
| CPU op fusion & Q8 cache (`38ad3d184`)   | Qwen3-0.6B Q4_K_M           | 117.4→123.7 t/s (+5.4%) | 1,962.4→2,223.0 t/s (+13.3%) |
| CPU op fusion & Q8 cache (`38ad3d184`)   | ERNIE-4.5-21B-A3B-PT Q4_K_M | 24.0→23.7 t/s (−1.0%)   | 537.8→576.1 t/s (+7.1%)      |

### Full CPU↔Vulkan native-quant parity (unit-test-verified — no models)

CPU now has a native int8 kernel for **every format Vulkan has a native mmq
kernel for**. The six below close the last of the gap; none has a small
supported-arch GGUF for an end-to-end coherence check (`IQ2_S`/`IQ3_S` are
big-model-only; `Q5_1`/`Q2_0` legacy; `MXFP4`=gpt-oss, supported since (see
[gpt-oss.md](../models/gpt-oss.md)); `NVFP4` bleeding-edge). Gate for these =
**bit-identical SIMD↔ scalar + tolerance-parity to the exact `dequant_block`
(tight 1e-3 vs the quantized-activation dot)** — strong on the math, no
coherence generation.

| Format    | commit    | notes                             |
| --------- | --------- | --------------------------------- |
| `Q5_1`    | `e7465ed` | affine, Q5_0 5-bit + Q4_1 min     |
| `Q2_0`    | `3f7c79e` | Bonsai ternary, 64-block, 2×Q8x32 |
| `MXFP4`   | `29ee2e5` | IQ4_NL + E8M0 scale (gpt-oss)     |
| `NVFP4`   | `06cc0ef` | MXFP4 codebook + per-16 UE4M3     |
| `IQ2_S`   | `8e616c3` | grid-codebook, expand-row-once    |
| `IQ3_S`   | `34fd4f2` | grid-codebook, per-32 scale       |
| `IQ2_XXS` | `aa07a2f` | grid, KSIGNS lookup, coherence ✓  |
| `IQ3_XXS` | `e97a913` | grid, token-identical to GPU ✓    |
| `IQ2_XS`  | `7e0fb1d` | grid, 9-bit index (unit-test)     |
| `IQ1_S`   | `93e3225` | 1-bit, `dl·(iprod + delta·asum)`  |
| `IQ1_M`   | `c70111f` | 1-bit, d-in-scales, per-8 delta   |

The grid/codebook set (`IQ2_XXS`/`IQ2_XS`/`IQ2_S`, `IQ3_XXS`/`IQ3_S`,
`IQ1_S`/`IQ1_M`) uses the expand-row-once → signed-i8 → per-group int dot
pattern; each mirrors `dequant_codebook` and is gated on a **tight 1e-3**
tolerance vs the exact decode. Coherence: `IQ3_XXS` is token-identical to the
GPU native path; `IQ2_XXS` matches leading tokens; the 1-bit `IQ1_S`/`IQ1_M` are
chaotic at the noise floor (int8/f32/CPU/GPU all diverge — the 1e-3 math check
is the correctness gate).

**CPU now natively handles EVERY weight quant format** — including ternary
`TQ1_0` (`b7a4201`) / `TQ2_0` (`6336df3`), fold `(digit−1)` into signed i8 +
single-scale int dot. Full parity with Vulkan's native set. TriLM-3.9B TQ2_0 on
the CPU (`6336df3`): decode tg64 7.3→12.2 t/s (+67%), prefill pp512 16.5→131.9
t/s (≈ 8×).

What is still open on the CPU backend is tracked under
[CPU in the backlog](../backlog/README.md#cpu).

## Cross-backend fast-kernel coverage

Which weight quant formats have a native fast kernel on CPU, Vulkan and Metal,
and each backend's decode strategy, is tracked in [`kernels.md`](kernels.md).

## Context: two regimes, two different bottlenecks

CPU inference splits hard by batch size, and the cache/bandwidth story is
different in each:

- **Decode (`m == 1`) is DRAM-bandwidth-bound.** A real model's weights are GBs
  (`Q4_K` 9B ≈ 5 GB; even a `Q2_K` 0.6B ≈ 180 MB) — all **≫ L3**. Every weight
  is read once per token, streamed contiguously from RAM. On a sequential stream
  the hardware prefetcher already saturates the memory controllers, so the only
  lever that scales decode is **fewer bytes streamed** (native quantization)
  plus **TLB** relief (hugepages). Software prefetch of weights is a wash here —
  the HW prefetcher already predicts the stream. At depth the KV cache is the
  cost instead: on a Ryzen 5 7600 with Qwen3-0.6B, attention over the cache was
  74% of decode self time at d4096 and 93% at d16384, and the weight GEMV 11%
  and 1% (see "Decode attention at depth" below; what is open is in
  [cpu-attention-at-depth](../plan/cpu-attention-at-depth.md)).
- **Prefill (`m > 1`) is compute + cache-reuse-bound.** Weights still stream,
  but each weight row is reused across `m` activation columns, so keeping the
  activation tile resident in L1/L2 is the lever. This is where blocking / tile
  sizing / fusion pay off.

### Reference hardware (dev box)

AMD Ryzen 9 9950X3D (Zen 5, 3D V-Cache): **128 MiB L3**, 16 MiB L2 (1 MB/core),
768 KiB L1d (48 KB/core), 16 cores / 32 threads, **1 NUMA node**. ISA: AVX-512
F/BW/VL/DQ/CD, **AVX-512-VNNI**, AVX-512-BF16, AVX-VNNI, F16C, 3DNow-prefetch.
The big X3D L3 helps prefill (a whole layer's activations + KV stay hot); it
does **not** rescue decode (weights still ≫ 128 MB).

## What is already done (do not redo)

- **Weights mmap'd native.** `Op::Linear` streams the row-major GGUF weight one
  row at a time straight from the mmap — no f32 materialization in RAM.
- **Int8-quantized-activation VNNI dots** for the common k-quants — **Q4_K,
  Q5_K, Q6_K, Q8_0, Q5_0** — with scalar→AVX2→AVX-512BW→VNNI kernels and up to
  **8-row cache-blocking tiles** (activation loaded once, reused across 8 weight
  rows). This is already the "native format, lossy-but-fast, cache- friendly"
  strategy; it is why a Q4_K_M model is already tight.
- **Prefill `Op::Linear` blocked for the caches one thread gets**
  (`crates/infr-cpu/src/prefill.rs`). On the packed VNNI GEMM a task holds
  several 8-row groups and runs them over the tokens a block at a time, so a
  block's activations are read from L2 once per group instead of streaming from
  L3 or DRAM once per group, and the tokens go through the whole weight a span
  at a time sized to the smallest last-level instance. The decode-once per-row
  kernels (`Q6_K`, `Q5_0` on x86-64 at AVX2 and up, and `Q4_K` below AVX-512,
  where its 8-row tile does not take it) decode a task's eight rows once and
  take the same token blocks and spans. The other per-row batch kernels decode
  their row on every call and keep the fixed schedule (eight rows a task, every
  token in one call) unless a size is forced: token blocks or spans there repeat
  the decode, and both measured slower (below). The sizes come from
  `infr_plat::cache` (the OS's cache report, each instance divided among the
  workers on it), with the formula and its constants in the module doc;
  `kernels.cpu.prefill_*` force them. Bit-identical under any blocking
  (`linear_prefill_is_bit_identical_under_every_blocking`). Measured below.
- **Prefill conv1d parallelized** over the virtual `[state‖x]` sequence
  (`ac9c228`). Bit-identical; isolated kernel ~7.3× but end-to-end flat (conv1d
  is <1% of GEMM-bound prefill).

## Prefill cache blocking: measured (2026-11-29)

Ryzen 9 9950X3D, Windows 11, 16 compute threads (one per core),
`infr --config <empty file> bench --dev cpu MODEL -p {512,2048} -n 0 -r 3`,
`main` at `30effffb` (A) against the change (B), six rounds with the order
flipped each round, under `agent-lock perf`. Each cell is the mean of the six
rounds' 3-rep averages, in t/s, with the range across rounds. Load is
`\Processor(_Total)\% Processor Time` averaged over each run, the bench itself
included.

| Model                      | Route       | pp512 A           | pp512 B            | pp2048 A        | pp2048 B        | Load A / B      |
| -------------------------- | ----------- | ----------------- | ------------------ | --------------- | --------------- | --------------- |
| Qwen3-1.7B Q4_K_M          | packed GEMM | 1081.9 (998–1149) | 1131.1 (1122–1146) | 643.3 (637–650) | 656.0 (635–665) | 34–40% / 41–45% |
| gemma-3-1b-it Q4_K_M       | per-row     | 574.0 (563–592)   | 577.2 (565–596)    | 496.7 (482–513) | 504.9 (494–514) | 48–53% / 49–52% |
| Llama-3.2-1B-Instruct Q8_0 | per-row     | 352.4 (341–360)   | 355.1 (344–363)    | 303.7 (295–307) | 305.6 (303–309) | 46–50% / 46–48% |

On the packed route the gain is about 2% at pp2048, and it repeated in two
earlier six-round runs of the same packed code (+1.6%, +2.0%); A's pp512 spread
here is wide, and the earlier runs put pp512 at +0.5% and +2.0%. The per-row
routes are within noise: they keep the fixed schedule. Two earlier versions also
blocked them. With L2 token blocks they lost 5.0% (gemma) and 3.2% (Llama) at
pp512 and gained 1.9% and 0.6% at pp2048; with spans only they lost 2.3% and
2.9% at pp512 and 3.8% and 3.5% at pp2048. A three-round check of the spans-only
build forced back to the fixed schedule (`prefill_rows = 8`, tokens and span
unbounded) matched A, so the loss was the blocking, not the code path.

Forced sizes on Qwen3-1.7B (three rounds each, two runs): the fixed schedule
matched A (pp2048 643.1 and 644.4); 16 rows and 32 tokens gave 657.6 and 647.8;
256 rows and 256 tokens lost badly (pp2048 561.7 and 564.9, pp512 801.7 and
820.9). The automatic sizes (11 groups of 8 rows and 92 tokens on the
2048-input, 12288-row gate/up projection) land with the best of them. The X3D
part's large L3 already serves the activations quickly, so a part with a smaller
L3 may gain more; that is not measured
([`cpu-prefill-blocking-left`](../backlog/cpu-prefill-blocking-left.md)).

**The span level.** Here the automatic span is 5888 tokens (half the smaller
CCD's 32 MiB L3 over 2848 bytes a token), so neither pp512 nor pp2048 ever
splits, and the rows above do not measure it. Forced spans that do split, each
span repacking every group, measured against no split:
`infr --config <empty file> bench --dev cpu unsloth/Qwen3-1.7B-GGUF:Q4_K_M -p 2048 -n 0 -r 3`,
with `INFR_CPU_PREFILL_SPAN` unset, 1024 or 512, one release build of the commit
"feat(cpu): size the prefill Linear blocking from the caches", six rounds of the
three with their order rotated each round, under `agent-lock perf` (no other
agent job ran; CPU load was not sampled for this run): no split 661.2 t/s
(657.9–666.1), span 1024 (two spans) 661.0 (651.8–667.6), span 512 (four spans)
659.1 (651.0–669.0). The split costs nothing measurable, so the span stays on.
With the ubatch raised so the span splits, up to activations past the last-level
cache, it moved no end-to-end figure on a Ryzen 5 7600 either (see "The span at
long prompts, and cache counters").

## Decode-once per-row kernels, blocked: measured (2026-11-30)

The per-row batch kernels for Q8_0, Q4_K, Q6_K and Q5_0 (x86-64, AVX2 and up;
Q4_K takes them only below AVX-512, where its 8- and 2-row tiles do not run) are
split into a decode and a per-token dot (`kernels/rows.rs`), so a prefill task
decodes its eight rows once per span and runs the automatic token blocks over
them (`prefill::for_decoded_rows_mut`). **Q8_0 takes the route only below
AVX-512** (see the conclusion at the end of this section), so its default-tier
rows below describe the decode-once build, not the shipped one. Ryzen 9 9950X3D,
Windows 11, 16 compute threads,
`infr --config <empty file> bench --dev cpu MODEL -p {512,2048} -n 0 -r 3`,
`main` at `4d1ec6f5` (A) against the change (B), six rounds with the order
flipped each round, under `agent-lock perf`; "AVX2" runs both builds with
`INFR_CPU_MAX_TIER=avx2`, which keeps every kernel's dispatch to its AVX2 code
(the build is still `target-cpu=native`, so it emulates an AVX2-only CPU only in
the kernels). Each cell is the mean of the six rounds' 3-rep averages, in t/s,
with the range across rounds. Load is `\Processor(_Total)\% Processor Time`
averaged over each run, the bench included: 31–50% throughout, no other agent
job.

| Model                      | Tier    | pp512 A         | pp512 B         | pp2048 A        | pp2048 B        |
| -------------------------- | ------- | --------------- | --------------- | --------------- | --------------- |
| gemma-3-1b-it Q4_K_M       | default | 593.8 (582–605) | 644.8 (640–650) | 517.7 (515–519) | 589.3 (573–595) |
| Llama-3.2-1B-Instruct Q8_0 | default | 361.8 (349–367) | 365.0 (363–367) | 307.5 (301–310) | 318.2 (315–320) |
| gemma-3-1b-it Q4_K_M       | AVX2    | 410.4 (408–415) | 442.1 (432–451) | 377.0 (375–379) | 419.7 (405–425) |
| Llama-3.2-1B-Instruct Q8_0 | AVX2    | 395.6 (391–399) | 410.9 (406–416) | 334.6 (333–337) | 356.2 (355–357) |

So +8.6% and +13.8% on gemma (its Q5_0 gate/up/q/k/v; its Q4_K and Q6_K
`ffn_down` takes the packed GEMM at the default tier), +0.9% and +3.5% on Llama
at the default tier (the AVX-512 Q8_0 dot), and +3.9% to +11.3% with AVX2
forced, every round of every cell but one Llama pp512 round (−0.4%) above A.

Two earlier schedules of the same kernels, each measured the same way, lost on
Llama pp512 at the default tier (a third build, meant to fix the first, ran the
first schedule by mistake and measured the same as it):

- **The cache-fit row count** (the packed GEMM's rule: as many rows as fit a
  quarter of L2, capped for balance: 4 to 64 rows a task on Llama): −1.0% (six
  rounds; −1.0% again in ten rounds of that cell alone), with gains elsewhere.
  Forcing 8 rows recovered it and forcing every token into one block lost 4.7%,
  so the task count, not the token blocks, was the cost: a per-row task's rows
  share nothing, and fewer tasks balance worse.
- **Eight rows a task, every row decoded before the first dot:** −1.5% at pp512
  (six rounds), and −2 to −3% at both counts with the token blocks off. Main's
  kernel dots each row straight after decoding it, while it is in L1, and so
  does the measured build (the table above): it decodes each row just before its
  first token block's dot.

**The same build on a Ryzen 5 7600** (Zen 4, AVX-512 VNNI, 32 MB L3, Linux, 12
compute threads; run by the Linux session): `main` at `f9048cc8` (A) against
`a9af7c58` (B, kernel-identical to the table above), the same command, six
rounds flipped, CPU 90–97% busy with the bench's own threads, no other job:

| Model                      | Route            | pp512 A | pp512 B | pp2048 A | pp2048 B |
| -------------------------- | ---------------- | ------- | ------- | -------- | -------- |
| Qwen3-1.7B Q4_K_M          | packed GEMM      | 443.2   | 442.9   | 257.7    | 258.5    |
| gemma-3-1b-it Q4_K_M       | decode-once Q5_0 | 212.4   | 228.1   | 200.8    | 215.6    |
| Llama-3.2-1B-Instruct Q8_0 | decode-once Q8_0 | 118.2   | 114.9   | 104.1    | 102.1    |

gemma gained 7.4% and 7.3%, above A in 6 of 6 rounds; Llama lost 2.8% and 1.9%,
below A in every round, with the ranges disjoint (46 tokens a block, 11 on the
9216-byte `ffn_down` rows).

**The same routes on an Intel i7-1355U** (Raptor Lake-U, AVX2 and AVX-VNNI, no
AVX-512, 12 threads, Arch Linux; run by the laptop's session): `main` at
`5d976bac` (A) against `6f5547ae` (B, the same AVX2 routes as `a9af7c58`), the
same command, six rounds alternated under `agent-lock perf`. Means in t/s:

| Model                      | Route            | pp512 A | pp512 B | pp2048 A | pp2048 B |
| -------------------------- | ---------------- | ------- | ------- | -------- | -------- |
| Qwen3-1.7B Q4_K_M          | decode-once Q4_K | 46.35   | 47.32   | 34.35    | 35.72    |
| gemma-3-1b-it Q4_K_M       | decode-once Q5_0 | 79.23   | 84.63   | 74.35    | 80.78    |
| Llama-3.2-1B-Instruct Q8_0 | decode-once Q8_0 | 78.25   | 77.74   | 61.05    | 64.04    |

Qwen3 gained 2.1% and 4.0% (every route there is per-row: Q4_K and Q6_K below
AVX-512), gemma 6.8% and 8.7%. Llama's means leave out round 3, whose B cells
had desktop interference: over the five clean rounds it lost 0.65% at pp512, B
lower in all five, and gained 4.9% at pp2048.

**So Q8_0 takes the decode-once route below AVX-512 only** (`q8_0_decodes_once`
in `crates/infr-cpu/src/exec/linear.rs`). At AVX2 it lost 0.65% at pp512 on the
i7-1355U and gained 4.9% at pp2048 there, and 3.9% and 6.5% on the 9950X3D held
to AVX2. By the CPU blocking rule (a gain and no loss) that was first declined,
then accepted by the owner (2026-11-30): the small loss is on short prompts, and
deep prefill, where it gains, is where speed matters more. At AVX-512 it lost at
both sizes on the 7600, so there Llama runs `main`'s kernels and schedule, with
the same bits, through the refactored `Q8_0Rows::batch` (which adds the
activation length checks); the 9950X3D's default-tier Llama row above describes
the decode-once build, not the shipped one. The AVX-512 decode-once question is
[`cpu-prefill-blocking-left`](../backlog/cpu-prefill-blocking-left.md).

**AVX-512 Q8_0 dot rewrite (2026-12-30).** The old AVX-512 Q8_0 kernel had no
AVX-512 VNNI arm and round-tripped every pair of 32-element blocks through
256-bit `abs`/`sign` + `vinserti64x4` + 2 dependent `f32` adds per pair, which
left default AVX-512 slower than `INFR_CPU_MAX_TIER=avx2` (where 256-bit
AVX-VNNI ran). Adding `vec_dot_q8_0_vnni` / `vec_dot_q8_0_dec_vnni` (512-bit
`+128` XOR bias + `_mm512_dpbusd_epi32` + `128 * q8.bsums`), replacing the
AVX-512BW kernel's 256↔512 lane inserts with pure 512-bit `abs` and mask-based
`sign`, reducing all 8 sub-blocks of a super-block in parallel, and accumulating
4 tokens at a time in exact scalar `f32` order (100% bit-identical across all
tiers) nearly doubled Q8_0 prefill on the Ryzen 9 9950X3D (Linux,
`infr --config /dev/null bench --dev cpu Llama-3.2-1B-Instruct-Q8_0.gguf -r 3`,
ABBA under `gatr perf`):

| Benchmark | Base default (A mean) | New AVX-512 VNNI (B mean) | Gain           | New AVX-512BW (`avx512`) | New AVX2 (`avx2`) |
| --------- | --------------------- | ------------------------- | -------------- | ------------------------ | ----------------- |
| pp512     | 356.2 (362.9, 349.5)  | 705.0 (701.1, 708.9)      | +97.9% (1.98×) | 684.1                    | 408.0             |
| pp2048    | 336.0 (336.0, 336.0)  | 625.4 (626.7, 624.1)      | +86.1% (1.86×) | 596.8                    | 377.0             |
| tg128     | 46.6 (45.0, 48.2)     | 46.8 (48.0, 45.5)         | +0.3% (flat)   | 47.8                     | 47.6              |

## The span at long prompts, and cache counters (2026-11-30)

CPU prefill cache blocking (S5 and S7), on a Ryzen 5 7600 (Zen 4, AVX-512 VNNI,
one 32 MiB L3, Linux 6.18.9, 12 compute threads; run by the Linux session, GPUs
idle, no other job). The pool reports
`ThreadShare { l2: 524288, llc: 33554432 }`: the L2 is a per-thread share, the
last level the smallest whole instance, and a route's span is half of that over
its activation bytes a token, rounded down to whole token blocks. On Qwen3-1.7B
that is 5852 tokens on the 2048-input projections (2848 bytes a token) and 1956
on the 6144-input `ffn_down` (8544 bytes), as `cpu prefill blocks` logs them.
Prefill runs in ubatch-sized chunks, so a span only splits when `-u` is raised
past it.

**The span (S5).**
`infr --config <empty file> bench --dev cpu unsloth/Qwen3-1.7B-GGUF:Q4_K_M -p P -n 0 -u P -r 2`,
automatic span against `prefill_span = 1000000` (no split) and
`prefill_span = 4096`, in t/s; CPU 99–100% busy system-wide, no other job:

| Prompt  | Build      | Rounds                | auto | spans under auto (2048-in / `ffn_down`) | no split | span 4096 |
| ------- | ---------- | --------------------- | ---- | --------------------------------------- | -------- | --------- |
| pp8192  | `8a4813e6` | 3, order rotated      | 43.4 | 2 / 5 (logged)                          | 43.1     | 43.0      |
| pp16384 | `d9211b2a` | 1 (about 44 min each) | 18.5 | 3 / 9 (computed, not logged)            | 18.5     | 18.5      |

The forced 4096 is smaller than the automatic span on the 2048-input projections
and larger on `ffn_down`. Unsplit, a pp8192 chunk's 2048-input activations
(about 23 MB) still fit the L3 and only `ffn_down`'s (about 70 MB) outgrow it;
at pp16384 both do (about 47 and 140 MB).

At pp8192 the per-round means are auto 43.7, 43.1, 43.3; no split 43.2, 43.5,
42.7; span 4096 43.0, 42.8, 43.1: auto +0.5% and span 4096 −0.4% against no
split, inside the round-to-round spread. At pp16384 all three ran 18.5 t/s
(spreads at most 0.3%); a second round was started and stopped, since one run
takes 44 minutes. Neither prompt measures the span well: at pp2048 a token takes
3.9 ms (258.6 t/s, below), which bounds the Linear work a token, against 23.1 ms
at pp8192 and 54 ms at pp16384, so the Linears are at most about 17% and 7% of
those runs and attention, which grows with depth, is the rest (pp16384 ran an
earlier build: the commit between them changed the per-row kernels, and every
Linear in these runs logged the packed GEMM). So the span has no end-to-end
effect at these depths, and its sizing stays; a change of a few percent inside
the Linears (about ±3% at pp8192) is below what these runs resolve.

**Cache counters (S7).** Automatic blocking (A) against the fixed schedule (B:
`prefill_rows = 8`, `prefill_tokens` and `prefill_span` 1000000), Qwen3-1.7B
Q4_K_M, `bench --dev cpu -p 2048 -n 0 -r 3` under `perf stat -x,`, release build
of `8a4813e6`, three rounds with the order alternated and two event groups of
five (the NMI watchdog holds the sixth counter, so nothing was multiplexed): six
runs per arm. At pp2048 the automatic span does not split, so this measures the
row groups and token blocks, not the span. Throughput: A 258.6 t/s
(255.0–261.1), B 252.4 (249.2–257.3), A +2.4%.

The counters cover the whole process, model load and the warm-up pass included,
so the ratios understate the blocked Linear's own change. The `amd_l3` uncore
PMU is not loaded on this host, so L3 misses are read from the core side: the L2
prefetches that also missed the L3, and the fills served from DRAM. Means over
each arm's three runs, in billions:

| Event                                                | A      | B      | B/A   |
| ---------------------------------------------------- | ------ | ------ | ----- |
| `cycles`                                             | 1649.3 | 1695.3 | 1.028 |
| `instructions`                                       | 2219.6 | 2216.1 | 0.998 |
| `l2_cache_req_stat.dc_access_in_l2`                  | 197.7  | 201.2  | 1.018 |
| `l2_cache_req_stat.ls_rd_blk_c` (L2 demand miss)     | 43.8   | 46.5   | 1.061 |
| `l2_pf_miss_l2_hit_l3.all` (L2 prefetch, L3 hit)     | 115.1  | 126.8  | 1.102 |
| `ls_dmnd_fills_from_sys.local_ccx` (demand fill, L3) | 37.6   | 37.8   | 1.005 |
| `l2_pf_miss_l2_l3.all` (L2 prefetch, L3 miss)        | 1.33   | 1.35   | 1.015 |
| `ls_any_fills_from_sys.dram_io_all` (any fill, DRAM) | 0.353  | 0.341  | 0.967 |
| `ls_dmnd_fills_from_sys.dram_io_near` (demand, DRAM) | 0.124  | 0.119  | 0.962 |

So the automatic blocks gain from L2 reuse: about 6% fewer L2 demand misses and
9% fewer L2 prefetches served from the L3, for about 3% fewer cycles and the
same instructions. DRAM fills are within about 4%, slightly higher under the
automatic blocks in every round (the weights stream once a pass either way).

## MoE expert GEMMs: blocking and task order, measured (2026-11-30)

CPU prefill cache blocking (S3). The staged `Op::MoeFfn` runs each expert's GEMM
over the bucket of tokens routed to it, as a flat list of 64-row tasks
(`moe::gemm_tasks`). Two changes were measured, both bit-identical and both now
behind a setting, off by default:

- **`kernels.cpu.moe_blocking`**: the expert GEMMs take the prefill blocking
  (`moe::stage_blocking`). A bucket larger than one token block holds its rows
  (packed 8-row groups at AVX-512 VNNI, the cached Q4_K pack, or decode-once
  rows below it) while its tokens pass a block at a time. The blocks logged
  (`RUST_LOG=infr_cpu=debug`, `cpu prefill blocks: MoE …`): on Qwen3-30B-A3B 92
  tokens a block on the Q4_K gate/up and 244 on the `ffn_down`, every group of a
  task held; on ERNIE-4.5-21B-A3B 72 and 120.
- **`kernels.cpu.moe_largest_first`**: the tasks are claimed largest bucket
  first (longest processing time first) instead of in expert order.

**The routing.** `infr bench`'s prompt at the time (token ids 0 to 99,
repeating) sent nearly every token to one expert: on Qwen3-30B-A3B at 1024-row
chunks one expert took 1010 to 1023 tokens in every layer and about half got
none (`INFR_MOE_COUNTS_DEBUG=1`). Real text spreads them: on 9 KB of markdown
the hottest expert takes 330 to 834, the median 13 to 44, the 90th percentile
144 to 196, and 100 to 128 of 128 experts get some. So every cell below was also
measured on real text. `infr bench` has since moved to seeded random ids across
the vocabulary (random ids, as `llama-bench` feeds; it draws
`rand() % n_vocab`), so the pp512 and pp2048 rows below are not comparable with
MoE bench figures taken after that change (see "The bench prompt's routing,
before and after" below). The real-text runs were:
`infr --config <empty file> run --dev cpu --max-new 1 MODEL "<prompt>"` with the
first 9000 bytes of this file (at `74d3b272`) as the prompt, 3236 tokens on
Qwen3 and 3543 on ERNIE, timed from the prefill line it prints (tokens over
milliseconds).

**Setup.** Ryzen 9 9950X3D, Windows 11, 16 compute threads, both models Q4_K_M
from the HF cache and resident in the page cache (about 44 GB free).
`infr --config <empty file> bench --dev cpu MODEL -p {512,2048} -n 0 -r 3` and
the real-text run, per build, the three builds rotated through all six orders
across six rounds (three at AVX2), under `agent-lock perf`, no other agent job;
`\Processor(_Total)\% Processor Time` averaged 21 to 36% over each run. A0 is
`main` at `74d3b272`. A is A0 with the largest-first order always on, and B is
A0 with the blocking always on: the measured builds predate the two settings, so
each ran its change unconditionally, with the same automatic sizes the setting
gives (on these two models the cache fit already held every group of a task, as
the setting's per-task cap now does). Each cell is the mean of the rounds in
t/s, with their range; each change against A0, with the rounds it was above A0
in.

| Model | Tier    | Cell   | A0                  | A (largest first)   | B (blocking)        | A/A0        | B/A0        |
| ----- | ------- | ------ | ------------------- | ------------------- | ------------------- | ----------- | ----------- |
| Qwen3 | default | pp512  | 417.8 (415.2–419.9) | 415.6 (407.8–418.6) | 415.2 (409.3–418.9) | −0.5% (1/6) | −0.6% (1/6) |
| Qwen3 | default | pp2048 | 239.4 (238.7–240.2) | 240.0 (236.0–241.5) | 240.8 (237.3–243.0) | +0.3% (5/6) | +0.6% (4/6) |
| Qwen3 | default | real   | 71.7 (67.9–73.5)    | 69.3 (68.5–70.4)    | 71.7 (70.3–73.6)    | −3.2% (1/6) | +0.1% (3/6) |
| ERNIE | default | pp512  | 482.1 (470.0–487.1) | 484.8 (481.8–488.4) | 484.0 (482.3–485.6) | +0.6% (2/6) | +0.4% (3/6) |
| ERNIE | default | pp2048 | 382.7 (381.3–383.9) | 383.7 (382.0–385.1) | 383.1 (375.1–385.5) | +0.3% (4/6) | +0.1% (5/6) |
| ERNIE | default | real   | 117.3 (114.1–119.9) | 113.7 (100.5–120.5) | 117.9 (116.7–119.8) | −3.0% (1/6) | +0.6% (5/6) |
| Qwen3 | AVX2    | pp512  | 128.6 (127.6–129.3) | 129.8 (129.1–130.2) | 130.8 (130.6–130.9) | +1.0% (3/3) | +1.7% (3/3) |
| Qwen3 | AVX2    | pp2048 | 103.4 (103.3–103.5) | 104.5 (104.4–104.7) | 106.5 (106.5–106.6) | +1.1% (3/3) | +3.0% (3/3) |
| Qwen3 | AVX2    | real   | 53.0 (52.2–54.5)    | 52.2 (51.6–52.8)    | 53.2 (52.8–53.7)    | −1.4% (2/3) | +0.4% (2/3) |
| ERNIE | AVX2    | pp512  | 115.7 (111.5–117.9) | 117.1 (114.4–118.8) | 119.8 (119.7–119.9) | +1.2% (2/3) | +3.5% (3/3) |
| ERNIE | AVX2    | pp2048 | 106.0 (105.7–106.3) | 106.4 (106.0–106.8) | 108.2 (106.3–109.2) | +0.3% (3/3) | +2.0% (3/3) |
| ERNIE | AVX2    | real   | 69.4 (69.2–69.7)    | 68.8 (67.7–69.9)    | 68.8 (67.4–70.1)    | −1.0% (1/3) | −0.9% (1/3) |

"AVX2" runs every build with `INFR_CPU_MAX_TIER=avx2`, where the blocked routes
are the decode-once kernels instead of the packed GEMM. An earlier six-round run
on Qwen3 at the default tier measured a third build, the blocking and the
largest-first order both always on, in place of B: A against A0 −0.8% / +0.8% /
−3.6% (pp512, pp2048, real; 2, 6 and 1 of 6 rounds above), and that build
against A −0.6% on real text (2 of 6) and +0.9% at pp2048 (6 of 6).

**So both stay off.** The largest-first order lost on real text on both models
at both tiers (about 3% at the default tier, below A0 in five rounds of six),
while gaining up to +1.2% on the old bench prompt (at AVX2), whose one hot
expert is the case it was meant for. The blocking gained on that prompt, up to
+3.0% at pp2048 and +3.5% at pp512 with AVX2 forced and every round above A0
there, but not on real text (+0.1% and +0.6% at the default tier, +0.4% and
−0.9% at AVX2, inside the spread): real text's buckets are a few hundred tokens
at most, which the per-call kernels already stream from a large L3. A CPU with a
smaller L3, or a longer chunk, may differ; both settings are kept so it can be
tried ([`cpu-prefill-blocking-left`](../backlog/cpu-prefill-blocking-left.md)).

**On the Ryzen 5 7600** (Zen 4, 32 MiB L3, Arch Linux, 6 compute threads,
2026-12-01), the smaller L3 the paragraph above asks about. One release build at
`9cae897b`, before `f67c4ced`, so `infr bench` still fed the old prompt (ids 0
to 99, the one-hot-expert case) as in the table above. Both settings were
measured through `--set`:

- **Blocking:** off against `kernels.cpu.moe_blocking=true`, alternated over
  three rounds per tier.
- **Largest-first:** one pair at the default tier.

The runs per arm and round were:

- `infr --config <empty file> bench --dev cpu MODEL -p 512 -n 0 -r 3` and the
  same at `-p 2048`;
- the real-text run above, with the same 9000 bytes (3236 tokens on Qwen3, 3543
  on ERNIE);
- a shorter real-text run, the first 1500 bytes (602 and 656 tokens).

Both models were Q4_K_M from the HF cache, in the page cache with about 27 GB
free. The runs were serialized by hand with no other job (no `agent-lock` on
this box). The busy share of all CPUs was 94 to 97% over each arm, more than six
workers on twelve logical CPUs alone would give; why was not looked into. The
1-minute load was 2.1 before the first arm and 10 to 12 before every later one,
the previous arm's own.

Each model's first arm (off, round 1) started from a cold mapping: its first
pp512 rep read 55.7 t/s on ERNIE and 14.1 on Qwen3, against about 200 and 170
warm. The pp512 column is therefore each round's fastest rep, not the mean of
three. Each cell is the mean of the three rounds in t/s, with the number of
rounds in which on was above off:

| Model | Tier    | Cell       | Off   | On (blocking) | On/off      |
| ----- | ------- | ---------- | ----- | ------------- | ----------- |
| Qwen3 | default | pp512 best | 173.9 | 171.7         | −1.2% (1/3) |
| Qwen3 | default | pp2048     | 89.9  | 90.7          | +0.9% (2/3) |
| Qwen3 | default | real       | 62.4  | 64.2          | +3.0% (2/3) |
| Qwen3 | default | short      | 156.4 | 155.8         | −0.4% (1/3) |
| ERNIE | default | pp512 best | 207.4 | 204.4         | −1.4% (1/3) |
| ERNIE | default | pp2048     | 154.0 | 149.0         | −3.2% (0/3) |
| ERNIE | default | real       | 116.4 | 115.9         | −0.4% (1/3) |
| ERNIE | default | short      | 198.2 | 195.5         | −1.4% (0/3) |
| Qwen3 | AVX2    | pp512 best | 46.5  | 47.0          | +1.1% (3/3) |
| Qwen3 | AVX2    | pp2048     | 37.0  | 37.1          | +0.3% (2/3) |
| Qwen3 | AVX2    | real       | 31.8  | 32.6          | +2.4% (3/3) |
| Qwen3 | AVX2    | short      | 45.6  | 45.7          | +0.2% (2/3) |
| ERNIE | AVX2    | pp512 best | 42.0  | 42.4          | +1.0% (3/3) |
| ERNIE | AVX2    | pp2048     | 38.4  | 39.1          | +1.8% (3/3) |
| ERNIE | AVX2    | real       | 36.1  | 36.4          | +0.9% (3/3) |
| ERNIE | AVX2    | short      | 41.9  | 42.1          | +0.3% (3/3) |

Qwen3's default-tier real-text gain rests on its cold first round. Off read 60.0
there, against 63.9 and 63.1 later, and that run decoded at 2.6 tok/s against
about 11 in every other arm: the old bench prompt before it had paged in little
more than one expert a layer. Without round 1, Qwen3's default-tier cells read
+0.1% (pp512 best), +2.1% (pp2048), +0.4% (real) and −1.7% (short), mixed signs
around level.

The largest-first pair at the default tier, one round each with largest-first
run first (not alternated), read as follows:

- **Qwen3:** −1.4% at pp512 (fastest rep), −1.1% at pp2048, +4.6% on real text
  and +1.0% short.
- **ERNIE:** +1.4%, +3.4%, +0.1% and −1.4%.

One unalternated round decides nothing at this spread.

**So on the 7600 the blocking stays off at the default tier, and may gain with
AVX2 forced.**

- **Default tier (AVX-512 VNNI):** it loses on ERNIE at every cell (−3.2% at
  pp2048, below off in all three rounds), and on Qwen3 it is level, with mixed
  signs, once the cold round is set aside.
- **AVX2 forced:** it was above off in 22 of 24 rounds across both models and
  every cell. Real text gains +0.9% and +2.4%, every round above off, and short
  text +0.2% and +0.3%. Nothing lost.

This is the result the 9950X3D did not give: there, the AVX2 real-text cells
were +0.4% and −0.9%, inside the spread. Three rounds a cell is thin for gains
this size. A per-tier default (blocking on at AVX2) needs it repeated over six
rounds, on real text and the new bench prompt. AVX2-only x86 CPUs are the ones
it would reach.

## The bench prompt's routing, before and after (2026-11-30)

`infr bench` used to feed token ids 0 to 99, repeating; it now feeds seeded
random ids across the vocabulary (`SeamModel::bench_prompt`). Measured on
Qwen3-30B-A3B Q4_K_M, CPU backend, Ryzen 9 9950X3D, Windows 11, 16 compute
threads, the model in the page cache. A is `97b7a379` (the old prompt), B is
this change; both release builds made beforehand, then one
`agent-lock perf --what "bench prompt routing before/after"` run with no other
agent job (CPU load not sampled).

**Routing.** One run per build of
`INFR_MOE_COUNTS_DEBUG=1 infr --config <empty file> bench --dev cpu MODEL -p 2048 -n 0 -r 1`,
the 48 layers' `MOE_COUNTS` lines of the first 1024-row chunk (128 experts, 8 a
token), summarized across layers as min / quartiles / max:

| Prompt         | Hottest expert's tokens        | Median expert's tokens | Experts with any token   |
| -------------- | ------------------------------ | ---------------------- | ------------------------ |
| A: ids 0 to 99 | 668 / 926 / 1000 / 1019 / 1023 | 0 / 0 / 0 / 0 / 12     | 44 / 54 / 57 / 61 / 93   |
| B: random ids  | 685 / 928 / 974 / 1017 / 1023  | 0 / 2 / 5 / 12 / 40    | 61 / 79 / 91 / 104 / 126 |

Random ids reach more experts (a median layer has 91 of 128 in use against 57)
and lift the median expert, but they do not spread the load the way real text
does: the hottest expert still takes more than 900 of 1024 tokens in 39 of 48
layers (38 with A), where on 9 KB of real text (above) it takes 330 to 834. This
run's A reads lower than the earlier figure for the same prompt quoted above
(1010 to 1023 in every layer, about half the experts idle); what differs between
the two readings was not looked into. A random sequence is not text either, and
this model sends most of it to one expert per layer. The new prompt is random
ids, as `llama-bench` feeds (it draws `rand() % n_vocab`; an MSVC build's
`RAND_MAX` of 32767 keeps a Windows `llama-bench` to ids below 32768).
`llama-bench`'s own routing was not measured.

Neither was the routing of any other MoE model, nor on a GPU backend, where the
same skew is expected since the routing is the model's. The prompt is not a
stand-in for real text, so MoE work is still measured on real text as well:
since 2026-12-01 that is `infr bench --workload text`
(`docs/perf/benchmarking.md`, "Workloads"), and the default workload decodes
random ids too.

**Throughput.**
`infr --config <empty file> bench --dev cpu MODEL -p 2048 -n 0 -r 3`, counts
off, A and B alternated over three rounds: A 242.0, 241.7, 241.8 t/s (mean
241.8), B 239.3, 239.6, 238.7 (mean 239.2), B −1.1% and below A in all three
rounds.

## Packed GEMM token tiles, measured (2026-11-30)

CPU prefill cache blocking (S4b). The packed AVX-512 VNNI GEMM
(`repack::q4k_gemm_group_out`, `repack::q6k_gemm_group_out`) runs a tile of
tokens through each pass over a packed 8-row group, so one 64-byte weight load
feeds a dpbusd chain per token of the tile. The tile was four tokens. It is now
`kernels.cpu.packed_tile` (4, 6 or 8; unset 8), on the dense `Op::Linear`, the
MoE expert GEMMs and the MoE router alike; a call's remainder runs as one
narrower pass instead of one pass per token, and the automatic token blocks are
whole numbers of the tile. Every width gives the same bits: each token's sums
are its own (`repack::bench::every_tile_width_gives_the_single_token_bits`, and
the Linear and MoE blocking tests run every width against the four-token tile).

**The microbench.** `repack::bench::packed_gemm_time_by_reduction_length` (an
ignored test, run by hand in release) times one 8-row group over 96 tokens on
one thread, every width interleaved over 15 rounds after a warm-up, in ns per
super-block per token. Ryzen 9 9950X3D, Windows 11, pinned to logical CPU 0
(`start /affinity 1`), under `agent-lock perf`, three runs; the tile-4 column is
the median of the three runs' medians, the ratios their range:

| Format | nb  | Group KiB | Tile 4 (ns) | 6/4         | 8/4         | Faster of 6 and 8 |
| ------ | --- | --------- | ----------- | ----------- | ----------- | ----------------- |
| Q4_K   | 3   | 8.4       | 7.63        | 0.899–0.910 | 0.880–0.899 | 8 (3/3)           |
| Q4_K   | 4   | 11.2      | 7.17        | 0.919–0.925 | 0.914–0.923 | 8 (2/3)           |
| Q4_K   | 8   | 22.5      | 6.98        | 0.933–0.935 | 0.916–0.922 | 8 (3/3)           |
| Q4_K   | 10  | 28.1      | 6.42        | 0.937–0.969 | 0.914–0.960 | 8 (3/3)           |
| Q4_K   | 12  | 33.8      | 7.16        | 0.919–0.925 | 0.892–0.895 | 8 (3/3)           |
| Q4_K   | 16  | 45.0      | 7.24        | 0.916–0.918 | 0.894–0.896 | 8 (3/3)           |
| Q4_K   | 24  | 67.5      | 6.39        | 0.947–0.949 | 0.922–0.940 | 8 (3/3)           |
| Q4_K   | 32  | 90.0      | 7.27        | 0.902–0.928 | 0.886–0.918 | 8 (3/3)           |
| Q4_K   | 40  | 112.5     | 7.05        | 0.922–0.937 | 0.901–0.920 | 8 (3/3)           |
| Q4_K   | 48  | 135.0     | 6.53        | 0.961–0.966 | 0.970–0.978 | 6 (3/3)           |
| Q4_K   | 56  | 157.5     | 7.21        | 0.935–0.937 | 0.921–0.930 | 8 (3/3)           |
| Q4_K   | 64  | 180.0     | 6.78        | 0.954–0.968 | 0.965–0.981 | 6 (3/3)           |
| Q4_K   | 80  | 225.0     | 7.21        | 0.940–0.954 | 0.948–0.966 | 6 (3/3)           |
| Q4_K   | 100 | 281.2     | 7.24        | 0.929–0.941 | 0.928–0.942 | 8 (2/3)           |
| Q6_K   | 3   | 9.1       | 8.30        | 0.975–0.981 | 0.960–0.963 | 8 (3/3)           |
| Q6_K   | 4   | 12.1      | 8.10        | 0.973–0.995 | 0.953–0.964 | 8 (3/3)           |
| Q6_K   | 8   | 24.2      | 8.23        | 0.960–0.966 | 0.932–0.938 | 8 (3/3)           |
| Q6_K   | 10  | 30.3      | 8.37        | 0.955–0.973 | 0.915–0.928 | 8 (3/3)           |
| Q6_K   | 12  | 36.4      | 8.04        | 0.983–0.986 | 0.923–0.926 | 8 (3/3)           |
| Q6_K   | 16  | 48.5      | 8.38        | 0.943–0.946 | 0.903–0.904 | 8 (3/3)           |
| Q6_K   | 24  | 72.8      | 8.26        | 0.941–0.948 | 0.896–0.905 | 8 (3/3)           |
| Q6_K   | 32  | 97.0      | 8.31        | 0.948–0.961 | 0.911–0.929 | 8 (3/3)           |
| Q6_K   | 40  | 121.2     | 8.33        | 0.956–0.957 | 0.922–0.929 | 8 (3/3)           |
| Q6_K   | 48  | 145.5     | 8.34        | 0.957–0.965 | 0.950–0.963 | 8 (3/3)           |
| Q6_K   | 56  | 169.8     | 8.72        | 0.938–0.954 | 0.912–0.935 | 8 (3/3)           |
| Q6_K   | 64  | 194.0     | 8.47        | 0.962–0.978 | 0.948–0.966 | 8 (2/3)           |
| Q6_K   | 80  | 242.5     | 8.65        | 0.965–0.976 | 0.968–0.983 | 6 (2/3)           |
| Q6_K   | 100 | 303.1     | 8.41        | 0.987–0.994 | 0.943–0.978 | 8 (3/3)           |

Every wider tile beats four at every `nb`, on both formats: 2 to 12% on Q4_K,
0.5 to 10% on Q6_K. Eight beats six almost everywhere; on Q4_K six wins at nb
48, 64 and 80 by about 1% but loses at 56 and 100, a pattern with no trend in
the group's size, so no break point by `nb` was taken. A packed 8-row group is
about 11 bytes per input element, so past roughly 4K inputs it no longer fits
L1d. The time per super-block per token does not rise as the group outgrows L1d
(8.4 to 303 KiB): there is no L1 ceiling to win back, which is why the
reduction-splitting slice (S4) was closed.

On a Ryzen 5 7600 (Zen 4, Linux), the same microbench at `9a03ac20`, pinned,
median of three runs solo and of six with the SMT sibling busy: Q6_K six tokens
6 to 8% faster than four at every `nb` and eight 5 to 6%, so six is best there;
Q4_K eight 0.5 to 5% faster (mostly 1.5 to 3% from nb 8 up), six 0 to 2%. No L1
ceiling either, solo or paired, up to 145 KiB groups; the paired run took about
1.95× the solo time, flat in `nb`, so the shared VNNI and load ports limit it,
not L1.

**End to end.** One release build of this change, the setting at 4, 6 and 8 (and
unset, then a variant that chose six for Q4_K rows of 48 or more super-blocks,
which matched eight within the spread), rotated each round, six rounds, under
`agent-lock perf` with no other agent job; CPU load was not sampled.
`infr --config <empty file> --set kernels.cpu.packed_tile=N bench --dev cpu MODEL -p {512,2048} -n 0 -r 3`
and real text, `infr run --dev cpu --max-new 1 MODEL "<prompt>"` with the first
9000 bytes of this file at `9a03ac20` (3236 tokens on the Qwen3 models, 3244 on
SmolLM3), timed from its prefill line. Ryzen 9 9950X3D, 16 compute threads, all
models Q4_K_M from the HF cache. Each cell is the mean of the six rounds in t/s,
with their range; each wider tile against four, with the rounds it was above
four in:

| Model         | Cell   | 4                      | 6                      | 8                      | 6/4         | 8/4         |
| ------------- | ------ | ---------------------- | ---------------------- | ---------------------- | ----------- | ----------- |
| Qwen3-1.7B    | pp512  | 1146.8 (1069.2–1172.5) | 1185.0 (1171.1–1200.6) | 1172.8 (1085.9–1202.9) | +3.3% (6/6) | +2.3% (5/6) |
| Qwen3-1.7B    | pp2048 | 663.5 (654.5–679.2)    | 680.1 (669.1–696.0)    | 680.4 (664.9–696.8)    | +2.5% (6/6) | +2.5% (6/6) |
| Qwen3-1.7B    | real   | 398.0 (380.4–405.4)    | 401.5 (392.7–406.5)    | 409.0 (403.4–421.7)    | +0.9% (5/6) | +2.8% (6/6) |
| SmolLM3-3B    | pp512  | 679.5 (647.3–716.4)    | 688.8 (649.2–743.7)    | 700.1 (678.4–757.5)    | +1.4% (3/6) | +3.0% (5/6) |
| SmolLM3-3B    | pp2048 | 466.8 (463.5–472.0)    | 479.0 (476.8–482.2)    | 481.8 (477.8–485.4)    | +2.6% (6/6) | +3.2% (6/6) |
| SmolLM3-3B    | real   | 278.2 (272.4–283.0)    | 284.3 (281.3–285.3)    | 278.7 (268.4–285.9)    | +2.2% (6/6) | +0.2% (3/6) |
| Qwen3-8B      | pp512  | 319.8 (308.4–323.6)    | 335.7 (334.7–337.1)    | 344.0 (342.7–345.6)    | +5.0% (6/6) | +7.6% (6/6) |
| Qwen3-8B      | pp2048 | 214.8 (212.0–217.0)    | 221.8 (219.8–223.4)    | 225.2 (224.1–226.0)    | +3.2% (6/6) | +4.8% (6/6) |
| Qwen3-8B      | real   | 149.5 (147.0–151.4)    | 152.8 (149.5–154.7)    | 153.0 (149.4–155.7)    | +2.2% (6/6) | +2.4% (6/6) |
| Qwen3-30B-A3B | real   | 69.2 (68.4–70.0)       | 70.5 (69.0–73.6)       | 70.2 (67.8–72.1)       | +2.0% (4/6) | +1.6% (5/6) |

**So the default is eight.** Both wider tiles gain over four at depth on every
dense model (pp2048 +2.5 to +4.8% at eight, every round above four), and
shallow; eight is ahead of six or level at pp2048 on all three and at pp512 on
two, and on real text the two trade places (six +2.2% against +0.2% on SmolLM3,
eight +2.8% against +0.9% on Qwen3-1.7B, level on Qwen3-8B and the MoE). Four,
six and eight stay behind the setting.

**End to end on the Ryzen 5 7600** (Zen 4, Arch Linux, 6 cores). Zen 4's
microbench preferred six on Q6_K, so this checks whether that holds end to end.
It used a release build at `9cae897b`, which has this change, and the same
commands as above with the setting at 4, 6 and 8. That build is from before
`f67c4ced`, so the bench prompt was the old ids 0 to 99; on a dense model the
work does not depend on the ids. The order was rotated each round over six
rounds, serialized by hand with no other agent job started (no `agent-lock` on
this box). The busy share of all CPUs over each run was 94 to 96%, and the
1-minute load stayed at 11 to 12 on 12 threads, which is the run itself.

The models were Qwen3-1.7B Q4_K_M (Q4_K except half its `attn_v` and `ffn_down`
layers and the tied embedding, which are Q6_K) and Qwen3-1.7B Q6_K, both from
the HF cache. The real text was the same 3236-token prompt. The pp512/pp2048
rounds and the real-text rounds were two separate six-round runs; a bench cell
is three reps a round, a real-text cell one prefill a round. Each cell is the
mean in t/s, with the range across rounds. The ratio columns give the rounds the
first tile was ahead in:

| Model             | Cell   | 4                   | 6                   | 8                   | 6/4         | 8/4         | 6/8         |
| ----------------- | ------ | ------------------- | ------------------- | ------------------- | ----------- | ----------- | ----------- |
| Qwen3-1.7B Q4_K_M | pp512  | 437.7 (433.9–448.1) | 443.7 (439.4–454.0) | 439.5 (437.5–443.5) | +1.4% (6/6) | +0.4% (5/6) | +1.0% (6/6) |
| Qwen3-1.7B Q4_K_M | pp2048 | 254.1 (251.2–257.3) | 255.2 (251.1–258.9) | 254.9 (252.3–259.7) | +0.4% (3/6) | +0.3% (4/6) | +0.1% (4/6) |
| Qwen3-1.7B Q4_K_M | real   | 193.8 (186.4–197.6) | 195.1 (188.2–201.0) | 190.8 (186.6–198.4) | +0.7% (5/6) | −1.6% (2/6) | +2.3% (6/6) |
| Qwen3-1.7B Q6_K   | pp512  | 378.6 (377.2–381.6) | 383.3 (382.0–385.2) | 383.1 (382.0–384.7) | +1.2% (6/6) | +1.2% (6/6) | +0.1% (4/6) |
| Qwen3-1.7B Q6_K   | pp2048 | 231.7 (230.5–232.6) | 234.3 (232.5–238.6) | 233.5 (232.1–236.5) | +1.1% (6/6) | +0.8% (6/6) | +0.3% (4/6) |
| Qwen3-1.7B Q6_K   | real   | 175.7 (170.5–181.7) | 182.3 (176.5–187.0) | 176.2 (175.3–178.3) | +3.7% (6/6) | +0.2% (4/6) | +3.5% (6/6) |

On the 7600 six is never behind eight. At pp512 and pp2048 the two are within
about 1%. On real text six leads by 3.5% on the Q6_K file, at least 0.6% in
every round, and by 2.3% on the Q4_K_M file, where the rounds range from +0.1%
(a near tie) to +4.9%. Eight gains much less over four here than on the 9950X3D:
at most 1.2% on the benches, against 2.3 to 7.6% there.

Six is ahead on the Q6_K file at every cell, so the microbench's preference
holds end to end there. On the Q4_K_M file the picture is weaker: six leads only
on real text, and that file's Q6_K tensors are about a fifth of its linear
weight bytes, enough to carry part of the gain; the microbench found eight 0.5
to 5% faster than six on Q4_K. So the data supports six for Q6_K on Zen 4 and
does not settle whether Q4_K should follow. On a 7600,
`--set kernels.cpu.packed_tile=6` is faster or level in every cell measured.

**Q6_K end to end on the 9950X3D** (2026-12-01). The same question on Zen 5,
with Q6_K files: a release build of `c5fc26ce`, the setting at 4, 6 and 8
rotated each round over six rounds, the commands above, pp512/pp2048 three reps
a round and one real-text prefill a round (the same 3236-token prompt), all in
one `agent-lock perf` run with no other agent job (34 minutes); desktop load was
not sampled. Ryzen 9 9950X3D, 16 compute threads; Qwen3-1.7B Q6_K and Qwen3-8B
Q6_K from unsloth's repos in the HF cache. Columns as in the 7600 table:

| Model           | Cell   | 4                      | 6                      | 8                      | 6/4         | 8/4         | 6/8         |
| --------------- | ------ | ---------------------- | ---------------------- | ---------------------- | ----------- | ----------- | ----------- |
| Qwen3-1.7B Q6_K | pp512  | 1081.6 (1060.3–1096.1) | 1098.3 (1085.1–1110.1) | 1104.0 (1087.0–1116.2) | +1.5% (6/6) | +2.1% (5/6) | −0.5% (2/6) |
| Qwen3-1.7B Q6_K | pp2048 | 655.2 (648.8–662.2)    | 660.7 (654.7–664.8)    | 665.4 (652.3–670.9)    | +0.8% (5/6) | +1.5% (5/6) | −0.7% (1/6) |
| Qwen3-1.7B Q6_K | real   | 381.6 (349.0–416.7)    | 389.4 (362.9–419.3)    | 395.8 (385.4–418.7)    | +2.0% (4/6) | +3.7% (6/6) | −1.6% (1/6) |
| Qwen3-8B Q6_K   | pp512  | 291.7 (288.4–292.7)    | 299.6 (297.3–301.6)    | 307.9 (306.6–308.3)    | +2.7% (6/6) | +5.6% (6/6) | −2.7% (0/6) |
| Qwen3-8B Q6_K   | pp2048 | 198.2 (197.0–198.6)    | 203.4 (202.5–204.3)    | 205.8 (200.5–207.3)    | +2.6% (6/6) | +3.9% (6/6) | −1.2% (1/6) |
| Qwen3-8B Q6_K   | real   | 132.8 (131.5–134.1)    | 135.5 (134.0–136.5)    | 137.0 (135.7–138.2)    | +2.0% (6/6) | +3.1% (6/6) | −1.1% (0/6) |

On Zen 5 eight is ahead of six on Q6_K in every cell, by 0.5 to 2.7%, and on
Qwen3-8B in at least five of six rounds per cell (every round at pp512 and on
real text). Both beat four everywhere. The 1.7B real-text rounds were noisy (the
four-tile range spans 349 to 417), but eight still won five of six there. So the
two CPUs disagree: Zen 4 favours six for Q6_K, Zen 5 eight, which a per-format
default cannot serve. The default stays eight; a per-CPU choice (six on Zen 4
for Q6_K) is the open option, and `--set kernels.cpu.packed_tile=6` remains the
setting to use on a 7600.

## Decode attention at depth, measured 2026-12-08

`Op::Attention` widened the whole f16 KV prefix to f32 on every call. A side
whose cache is f16 or f32, with no emulation rounding on it, is now read in
place and widened inside the QK dot and the weighted value sum (bit-identical
output; held by the tests
`attention_reads_kv_in_place_bitwise_like_the_widened_copy`,
`attention_over_one_kv_cache_matches_the_widened_copy_bitwise`,
`dot_n_f16_matches_dot_on_widened_rows_bitwise` and
`axpy_f16_matches_axpy_on_widened_row_bitwise`, all in `infr-cpu`).

Ryzen 5 7600, 6 threads, kernel 7.3.7, `Qwen3-0.6B` `Q4_K_M`, llama.cpp
`db11654` (`-ngl 0 -dev none -t 6 -p 0 -n 64 -d D -r 3`), `infr`
`--config <empty> bench --ngl 0 -t 6 -p 0 -n 64 -d D -r 3`.

**Method.** The whole A/B was one
`gatr perf --what "decode attention ABBA: ..." --expires 420` call; before each
bench run its script waited for load below 1.0 and `Tctl` (the `k10temp` sensor,
`hwmon5`) below 60 C. Both binaries were built with
`cargo build --release --locked -p infr-cli`, A from a `git archive` export of
`dd186a6b` and B in the worktree at `cc021d6f`, both with the tracked
`.cargo/config.toml` (`target-cpu=native`). Load never fell below 0.84 in this
block, so about one core was busy outside the agents' jobs; the cause is not
known.

**Profile before the fix** (samply, self time, `infr` at `816ad00a`; the bench
lines were `tg32` 19.5 t/s at d4096 and 3.0 t/s at d16384, 1 rep). The decode
window is a time cut, not a marked region: the last 1.5 s at d4096 and the last
10 s at d16384, against `tg32` runs of about 1.6 s and 10.7 s. The denominator
is all samples on all 25 threads, idle ones included. That `execute_with`
closure #47 is the attend body is an inference from its inclusive time (43.94%,
close to its 22.30% self plus the 21.04% of `dot_n_scalar`, which sum to
43.34%); the profile names only the closure number.

| self time                               | d4096 | d16384 |
| --------------------------------------- | ----- | ------ |
| `kv_prefix_f32` widen closure           | 30.9% | 41.9%  |
| `dot_n_scalar` (the QK dots)            | 21.0% | 27.4%  |
| the attend closure (`execute_with` #47) | 22.3% | 23.8%  |
| weight GEMV (`vec_dot_q4k` + `q6k`)     | 10.6% | 1.3%   |

**A/B.** A = `infr` at `dd186a6b` (code equal to the fix's parent), B = the fix
(`cc021d6f`, the tree of `ae6709a9`). Order per depth A B llama llama B A. Every
run's avg t/s of 3 reps, with load and `Tctl` (C) at its start:

| depth | A run 1 | B run 1 | llama run 1 | llama run 2 | B run 2 | A run 2 | load / Tctl, in that order                           |
| ----- | ------- | ------- | ----------- | ----------- | ------- | ------- | ---------------------------------------------------- |
| 0     | 121.56  | 122.74  | 129.99      | 131.49      | 123.15  | 121.68  | 0.97/52, 0.97/57, 0.98/53, 0.98/56, 0.98/57, 0.99/53 |
| 4096  | 19.60   | 30.34   | 40.44       | 40.06       | 30.14   | 20.13   | 0.99/59, 0.91/54, 0.97/54, 0.90/54, 0.95/54, 0.97/54 |
| 16384 | 2.99    | 7.97    | 12.18       | 11.53       | 7.79    | 2.97    | 0.84/53, 0.94/54, 0.86/54, 0.88/53, 0.86/53, 0.91/54 |

| depth | A mean | B mean | llama.cpp mean | B / A | B / llama.cpp | A / llama.cpp |
| ----- | ------ | ------ | -------------- | ----- | ------------- | ------------- |
| 0     | 121.62 | 122.95 | 130.74         | 1.01x | 0.94x         | 0.93x         |
| 4096  | 19.87  | 30.24  | 40.25          | 1.52x | 0.75x         | 0.49x         |
| 16384 | 2.98   | 7.88   | 11.85          | 2.64x | 0.67x         | 0.25x         |

Means are of the two runs' avg t/s. **Trade-off:** none shallow. At d0 B is
above A in both pairs (122.74 and 123.15 against 121.56 and 121.68), +1.1% on
the means, so there is no shallow cost; d4096 and d16384, where coding agents
run, gained 1.5x and 2.6x. The weight GEMV is 10.6% of d4096 self time before
the fix, plus 9.2% in thread-start self time (most likely pool workers spinning
or idle; an inference from the frame, not confirmed), so at d4096 attention is
the main cost but the weights are not negligible.

`infr` is still below llama.cpp at depth; the remaining attention time is the QK
dots, the PV axpy (`axpy_f16_scalar`) and the attend body, profiled after the
fix in "Profile after the fix, and one task per KV head" below. Not measured:
decode at d32768, and prefill at d16384 / d32768.

The two llama.cpp runs at d16384 in the baseline before the change disagreed by
23% (10.90 and 8.39 t/s, reps 10.90 / 10.91 / 10.90 against 8.39 / 8.38 / 8.39,
loads 0.88 and 0.93). The llama.cpp d16384 pair here (12.18, 11.53) against
10.90 and 8.39 in the earlier baseline suggests 8.39 was the outlier,
unexplained.

### Profile after the fix, and one task per KV head (2026-12-09)

Recorded 2026-12-09: a profile of the fix as landed (`807302e1`), and the parked
branch `rdna4-linux/b108-gqa-share` (`cc35e2a4`, on `3972a660`, one attention
task per KV head) measured against its parent, with the same load and `Tctl`
waits and llama-bench `db11654` as the A/B above.

**Where the time is (profile of `807302e1`, 2026-12-09).** samply, decode window
self time over all threads (the last 4.0 s / 1.0 s of a tg32 run, against runs
of about 4.1 s / 1.08 s), Ryzen 5 7600, 6 threads, `Qwen3-0.6B` (16 heads, 8 KV
heads, head_dim 128, 28 layers): at d16384 `dot_n_f16_scalar` (QK) 42.4%,
`axpy_f16_scalar` (PV) 33.3%, the attend body 11.3%, the pool's `worker_loop`
3.1%, the weight GEMV 3.9%; at d4096 28.0%, 29.1%, 10.0%, 10.5% and 13.4%. Each
profile is `samply record --save-only --unstable-presymbolicate` around
`infr --config <empty> bench <model> --ngl 0 -t 6 -p 0 -n 32 -d D -r 1`.

ABBA under `gatr perf` (A = `3972a660`, B = `cc35e2a4`, llama-bench `db11654`
between; per cell `A B llama llama B A`, tg64 is `-p 0 -n 64` and pp512
`-p 512 -n 0`, `-r 3` at d0 and d4096, `-r 2` at d16384 and `-r 1` planned at
d32768, each run waiting for the 1-minute load below 1.0 and `Tctl` below 60 C),
avg t/s per run:

| cell        | A 1    | A 2    | B 1    | B 2    | llama.cpp         |
| ----------- | ------ | ------ | ------ | ------ | ----------------- |
| tg64 d0     | 122.15 | 122.59 | 121.61 | 122.58 | 131.39 / 131.58   |
| pp512 d0    | 797.85 | 797.84 | 775.19 | 786.22 | 1041.48 / 1028.03 |
| tg64 d4096  | 30.35  | 29.61  | 25.47  | 23.81  | 40.26 / 40.14     |
| pp512 d4096 | 82.05  | 85.15  | 80.61  | 79.83  | 284.56 / 284.13   |

tg64 d0 overlaps; the other three cells have both B runs below both A runs (tg64
d4096 about −18%, pp512 d4096 about −4%, pp512 d0 about −2%). The run was
stopped at a wrap-up after A's first tg64 d16384 run (7.80 t/s, `-r 2`); no
d16384 or d32768 cell was completed.

**Prefill at depth, first measured (2026-12-09, same table).** With the CPU
bench fixed (`3972a660`), `infr` pp512 at d4096 is 82.05 / 85.15 t/s against
llama.cpp 284.56 / 284.13: 0.29x, a larger gap than decode's. pp512 at d0 is
0.77x (797.85 / 797.84 against 1041.48 / 1028.03). Prefill at d16384 and d32768
is not measured.

## AVX-512 F16 dots and bit-identical op fusion, measured (2026-12-25)

Ryzen 9 9950X3D (Zen 5, `avx512bf16` + `avx512f` + `avx512vnni`), Linux
`7.3.10-arch1-1`, release build at `34f67f38a` (with CPU op fusion and the Q8
activation cache from `38ad3d184`),
`INFR_DEV=cpu ./target/release/infr bench <model> -p 512 -n 0 -r 3` (`pp512`)
and `-p 512 -n 128 -r 3` (`tg128`) in ABBA order (A = shipped path, B = toggled
baseline).

**16-wide AVX-512F F16 dots** (`--set kernels.cpu.reference=false` vs `true`;
`reference=true` keeps the 8-lane scalar-exact order):

| Model                                | Shape | `reference=true` | `reference=false` | Delta  | ABBA medians (A / B / B / A)      | Spread   |
| ------------------------------------ | ----- | ---------------- | ----------------- | ------ | --------------------------------- | -------- |
| `unsloth/ERNIE-4.5-0.3B-PT-GGUF:F16` | pp512 | 866.5 t/s        | 1,190.7 t/s       | +37.4% | 1,192.9 / 854.5 / 878.4 / 1,188.5 | 0.5–2.7% |
| `unsloth/ERNIE-4.5-0.3B-PT-GGUF:F16` | tg128 | 81.2 t/s         | 82.9 t/s          | +2.1%  | 82.6 / 81.0 / 81.3 / 83.2         | —        |

The `pp512` run gains strongly (+37.4% on F16 via 16-wide `vcvtph2ps` +
`vfmadd231ps`); `tg128` is DDR5 bandwidth-bound.

**What BF16 weights run now.** The 16-wide AVX-512F dot over f32 activations,
and the FMA or scalar dot below AVX-512. Its
[speed on Zen 5 is unmeasured](../backlog/bf16-dot-zen5-speed.md).

**Declined: a `vdpbf16ps` dot for BF16 weights.** It was built (`34f67f38a`) and
removed, on two counts measured on a Ryzen 5 7600. Accuracy: it rounds the f32
activations to bf16, which moves the results far further than another summation
order does (first table below). Speed: it gained +2.2% on `pp512` over the
AVX-512F dot and was level on `tg128` and `pp4` (second table), below the 10% it
would take to keep it. The `pp512` gain is within the spread: the two
`vdpbf16ps` passes are 7.8% apart and the two AVX-512F ones 4.9%, and pass by
pass the gain is +3.6% and +0.8%.

Each table below compares the two dots within one build, made before the
removal. The tables come from two builds, but neither dot's code differs between
them, and the AVX-512F dot is the one that landed. `vdpbf16ps` was compared with
it on Zen 4 only.

Accuracy against the CPU reference (`unsloth/Qwen3-0.6B-GGUF:BF16`, the
tolerance gate's three prompts of 12, 34 and 180 tokens with 32 decode steps
each; worst over all prompts and phases). Top-1 agrees with the reference at
every scored position, near ties excluded, in all three. A row's logit deviation
is the largest absolute difference between it and the reference row, each
centred on its own mean, divided by the reference row's range (max − min):

| Path                                | KL max    | Largest phase mean KL | Lowest top-k cosine | Largest logit deviation |
| ----------------------------------- | --------- | --------------------- | ------------------- | ----------------------- |
| `vdpbf16ps` (removed)               | 5.2318e-4 | 9.7404e-5             | 0.9994593           | 4.0140e-3               |
| AVX-512F, f32 activations (default) | 1.3206e-6 | 1.6458e-7             | 0.9999982           | 1.9676e-4               |

AVX2 (`kernels.cpu.max_tier=avx2`) is 0 on every metric: the reference's bits.

Speed in t/s, both passes (Ryzen 5 7600, Windows 11, 6 threads, 2026-12-27,
under `gatr perf`, order A B C L L C B A after a warm-up).
`infr bench Qwen3-0.6B-BF16.gguf --dev cpu -t 6` with `-p 512 -n 0 -r 5`
(`pp512`), `-p 0 -n 128 -r 2` (`tg128`) and `-p 4 -n 0 -r 5` (`pp4`). llama.cpp
is upstream `b3dceab` (2026-12-07), its Vulkan build's `llama-bench` run with
`-dev none -ngl 0 -t 6` and the same `-p`, `-n` and `-r`:

| Path                                    | pp512           | tg128         | pp4             |
| --------------------------------------- | --------------- | ------------- | --------------- |
| `vdpbf16ps` (removed)                   | 270.76 / 251.14 | 43.83 / 43.78 | 201.90 / 201.03 |
| AVX-512F (default)                      | 261.44 / 249.15 | 44.05 / 43.98 | 201.60 / 199.52 |
| AVX2 (`max_tier=avx2`)                  | 138.95 / 138.46 | 44.02 / 43.89 | 132.41 / 131.30 |
| llama.cpp                               | 311.96 / 260.89 | 45.30 / 45.26 | 164.48 / 167.49 |
| infr/llama.cpp (AVX-512F row, of means) | 0.89            | 0.97          | 1.21            |

llama.cpp's second `pp512` pass is 16% below the first, so that ratio is loose.
Not run: `pp512@d16384` and `pp512@d32768`; they were skipped for a kernel that
was being removed, and are listed in the
[backlog item](../backlog/bf16-dot-zen5-speed.md).

**Bit-identical CPU op fusion and Q8 activation cache**
(`--set kernels.cpu.fuse=true` vs `false`):

| Model                                      | Shape | `fuse=false` | `fuse=true` | Delta  | ABBA medians (A / B / B / A)          | Spread   |
| ------------------------------------------ | ----- | ------------ | ----------- | ------ | ------------------------------------- | -------- |
| `unsloth/Qwen3-0.6B-GGUF:Q4_K_M`           | pp512 | 1,962.4 t/s  | 2,223.0 t/s | +13.3% | 2,217.8 / 1,979.6 / 1,945.2 / 2,228.2 | 1.6–3.7% |
| `unsloth/Qwen3-0.6B-GGUF:Q4_K_M`           | tg128 | 117.4 t/s    | 123.7 t/s   | +5.4%  | 128.5 / 116.6 / 118.1 / 118.8         | —        |
| `unsloth/ERNIE-4.5-21B-A3B-PT-GGUF:Q4_K_M` | pp512 | 537.8 t/s    | 576.1 t/s   | +7.1%  | 579.2 / 539.1 / 536.5 / 573.0         | 0.2–2.2% |
| `unsloth/ERNIE-4.5-21B-A3B-PT-GGUF:Q4_K_M` | tg128 | 24.0 t/s     | 23.7 t/s    | −1.0%  | 23.2 / 23.9 / 24.0 / 24.2             | —        |

Dense prefill and decode both gain (+13.3% `pp512`, +5.4% `tg128`); MoE prefill
gains +7.1% while MoE `tg128` stays DDR5 bandwidth-bound (−1.0% within noise).

## The bottleneck ranking (why the list is ordered as it is)

1. **Fewer bytes (native quant coverage)** — dominant decode lever.
2. **Hugepages / madvise on the weight mmap** — real TLB win on the GB stream.
3. **Op fusion** — cuts intermediate DRAM round-trips.
4. **Prefill cache blocking** — landed, sized per CPU, on the packed GEMM and
   the decode-once per-row kernels (above).
5. **Software prefetch** — micro-opt, usually a wash. Not a strategy.

---

## Worklist

The worklist's quant-coverage, madvise, DeltaNet head-parallel, AVX-512 f16/bf16
dots (`34f67f38a`), and bit-identical op fusion (`38ad3d184`) slices all landed
(results snapshot and sections above). The declined DeltaNet input-clone
elimination is in "DeltaNet input-clone elimination — declined", below.

**Re-bless discipline** for any CPU slice that changes precision: a golden only
gets re-blessed after the new output is _verified correct/coherent_ — never
blind-accept a diff. For a precision flip that means confirming the model still
generates sane, coherent text (compare a short generation against the f32/GPU
path) AND that the CPU result matches the GPU int8 result within tolerance. A
golden diff that changes _which_ tokens are produced in a way that looks like
garbage is a bug, not a precision flip.

## Measurement (useful throughout)

"Should help in theory" gets verified with counters, not intuition. `perf` is
**not installed** on the dev box; installing it (or an equivalent that reads
`LLC-load-misses`, `dTLB-load-misses`, `stalled-cycles-backend`) lets us
classify each stall as DRAM-bound (→ only fewer bytes helps), TLB-bound (→
madvise / hugepages), or cache-miss slack (→ cache blocking). For hotspot
attribution use `samply` (never ad-hoc timers); for A/B throughput use
`infr bench --dev cpu` / `infr compare`.

## Software prefetch — explicitly deprioritized

Explicit `_mm_prefetch` of weights is a micro-opt, not a strategy: the HW
prefetcher already predicts the sequential weight stream, and a mistuned
prefetch distance evicts useful lines. Only revisit if `perf` shows
latency-bound (not bandwidth-bound) stalls on an _irregular_ access pattern.

## DeltaNet input-clone elimination — declined

Measured 2026-07-22; recorded here when the worklist's open items moved to the
backlog (2026-11-10).

Declined, kept so it is not re-proposed: **DeltaNet input-clone elimination**.
The DeltaNet arm clones `q/k/v` to split borrows; measured ~216 MB of memcpy per
512-token prefill on the 9B, about 0.1% of a ~4.7 s prefill, with no RSS cost
and nothing to clone at decode. Revisit only if a profile flags DeltaNet
allocation.

## DeepSeek V4 on the CPU

Each entry keeps the model or shape, the raw number, and the date and hardware
the source recorded.

### DeepSeek V4 compressed layers

Entry dated 2026-11-16; a quiet Ryzen 9 9950X3D, 32 threads, CPU backend.
`dsv4_cpu_bench.rs` times one decode row at V4-Flash's geometry over random f16
caches:

- CSA layer at 64k context: 1.05–1.15 ms/token in total (indexer 0.36–0.39 ms,
  attention 0.71–0.77 ms).
- HCA layer: 0.66–0.70 ms/token. Over the compressed layers, about 21 × 1.1 + 20
  × 0.7 ≈ 37 ms/token.
- Attention is flat in the context: 0.63–0.77 ms from 2k to 64k. The HCA layer
  at 2k (16 compressed rows) takes 0.23–0.24 ms.
- Batched prefill and the routed-expert MoE prefill bench: "DeepSeek V4 prefill
  on the CPU", below.

**What the bench does not show.** It runs each op as its own graph, so the pool
has parked between ops: the small fixed costs are an upper bound. It repeats one
layer's caches (16 MiB compressed, 4 MiB indexer), which stay in L3, where a
real decode walks every compressed layer's: the absolute figures are best cases.

**The indexer at V3.2's shape** (one key per token, 64 heads x 128, `top_k`
2048, f16 keys, 32 threads, 2026-11-16; a bench that is not in the tree, equal
output digests; no V3.2 model was run), before and after `f2508d21`:

| rows x keys | before (ms) | after (ms) |
| ----------- | ----------- | ---------- |
| 512 x 4096  | 462–464     | 39.9       |
| 512 x 16384 | 2030–2037   | 149–151    |
| 32 x 16384  | 134–143     | 9.5        |
| 1 x 16384   | 61          | 0.37       |

### DeepSeek V4 CSA layer on the CPU

Entry dated 2026-11-16. The CPU's compressed layers skip masked keys and score
the indexer in parallel (the mechanism, and why the output bits do not change,
are in [`deepseek-v4.md`](../models/deepseek-v4.md)). Measured with
`crates/infr-llama/tests/dsv4_cpu_bench.rs` (one decode row of one layer at
V4-Flash's geometry — 64 heads of 512, raw window 128, indexer 64 heads × 128,
`top_k` 512 — over random f16 caches; median ms; 32 threads on a Ryzen 9
9950X3D, total CPU load 0-3% before and after, no other build or bench running).
Synthetic and op-level; the real file's per-token cost is disk-bound
([`dsv4-real-file-on-cpu`](../backlog/dsv4-real-file-on-cpu.md)) and was not
broken down by op. Two interleaved rounds, the commit before (`0be008dd`) then
`f2508d21` ("pay only for kept V4 compressed blocks"):

| context | CSA blocks | indexer before | indexer after | CSA attention before | CSA attention after | CSA layer before | CSA layer after |
| ------- | ---------- | -------------- | ------------- | -------------------- | ------------------- | ---------------- | --------------- |
| 2k      | 512        | 1.24 / 1.15    | 0.063 / 0.061 | 0.73 / 0.62          | 0.69 / 0.72         | 1.88 / 1.78      | 0.75 / 0.78     |
| 8k      | 2 048      | 4.82 / 4.86    | 0.079 / 0.080 | 2.53 / 2.28          | 0.69 / 0.68         | 7.34 / 7.12      | 0.77 / 0.76     |
| 32k     | 8 192      | 19.36 / 19.33  | 0.201 / 0.196 | 7.79 / 9.44          | 0.63 / 0.71         | 27.07 / 28.75    | 0.83 / 0.91     |
| 64k     | 16 384     | 38.78 / 38.61  | 0.389 / 0.355 | 18.85 / 18.82        | 0.77 / 0.71         | 57.51 / 57.21    | 1.15 / 1.05     |

The CSA layer is the indexer, its top-k mask and the attention; the mask is a
few microseconds at every size. The HCA layer's attention (16 to 512 compressed
rows, no bias, all kept) did not change: 0.23-0.82 ms before; the figures after
are in "DeepSeek V4 compressed layers" above. At 64k context the compressed
layers went from about 21 × 57 + 20 × 0.7 ≈ 1.2 s per token to the ≈ 37 ms
there. What dominates is the attention's 64 heads each reading the same kept
rows ([`dsv4-cpu-attention-rereads`](../backlog/dsv4-cpu-attention-rereads.md)).

The synthetic file end to end (ratios `[0, 4, 128, 4, 0]`, `top_k` 5, prefill
token by token) is unchanged within noise: 512 tokens in 1724 / 1699 ms before
and 1683 / 1702 ms after. Its indexer took 16.4 ms of the run before and 0.8 ms
after (`INFR_PROF_OPS=1`); a first cut split its tiny keys over the pool and
took 223 ms, which is why a scoring task has a minimum amount of work.

### DeepSeek V4 prefill on the CPU

Entries dated 2026-11-16 (batched) and 2026-11-17 (layer-major); design and
residency hints in [`deepseek-v4-prefill.md`](../models/deepseek-v4-prefill.md).

#### Batched prefill

Measured (32 threads, Ryzen 9 9950X3D, CPU load about 1% before,
`crates/infr-llama/tests/dsv4_cpu_bench.rs`, two interleaved rounds, the same
binary with `INFR_UBATCH=1` and without): the synthetic canonical file
(`dsv4_cpu_fixture_bench`) prefills 64 / 256 / 512 tokens in 198.9 / 809.4 /
1589.1 ms and 192.5 / 824.4 / 1620.2 ms one position per graph, and in 19.0 /
22.7 / 27.9 ms and 17.6 / 21.8 / 27.5 ms batched (322 → 18 337 tokens/s at 512),
with the same logits digests. That gain is almost all per-graph fixed cost (a
build, a compile and an execute per position on a file whose weights are a few
megabytes); it predicts nothing about the real file (those prompts fit in one
chunk at the default height, so 512 or 1024 makes no difference to them). What
does is one V4-Flash routed-expert layer (`dsv4_cpu_moe_prefill_bench`, run with
`INFR_DSV4_MOE_BENCH=1`: `n_embd` 4096, 256 experts, 6 used, 2048 wide, Q2_K
banks held in RAM; two rounds): one row costs 5.73 / 5.70 ms, a chunk of 64 rows
2.81 / 2.82 ms per row (2.8 ms/row at 64 rows and barely any gain at 16), of 256
1.21 / 1.21, of 512 0.81 / 0.81 and of 1024, the default height, 0.63 / 0.62, so
9.1 / 9.2 times less per position at the default chunk. The one-row baseline
repeats the same row, so its experts stay warm in L3, which a real prompt's
distinct tokens do not: the ratio is conservative. On the real file the banks do
not fit in RAM and stream from disk one routed expert at a time, where a chunk
reads each routed expert once for all the rows that route to it instead of once
per token; that saving was not measured on a long prompt (a 5-token one prefills
in 16.2 s with a 12 GB arena, §
[`dsv4-real-file-on-cpu`](../backlog/dsv4-real-file-on-cpu.md)).

#### Layer-major prefill

**Reads, synthetic** (counters, asserted): `infr_cpu`'s
`layer_major_chunks_read_each_routed_expert_once` (six layers, top-4 of 32,
eight 8-row chunks, a pool of one layer's experts) reads 546 blocks layer-major,
exactly the blocks routed to, against 889 with sweep hints and 2177 chunk-major;
`a_finished_layer_is_evicted_before_older_residents` reads 354 instead of 546 on
a second prefill with the demotions. Through the runner
(`dsv4_emit/tests/paging.rs`: the canonical layout with 32 experts of 32 KiB a
bank, 480 expert blocks, a 600-token prompt in three chunks of 256): 456 reads
with an arena holding every block, 502 layer-major with 120 slots (the prompt's
reads plus at most the decode step's 60 misses), 1293 chunk-major with the same
120 slots, and in chunks of 37 the automatic rule keeps chunk-major (5622
reads); the logits are bit-identical.
`the_last_rows_experts_survive_a_layer_major_prefill` (`infr_cpu`) replays the
prompt's last row alone after a layer-major prefill and reads nothing (red with
nothing kept).

**Reads and time, real file** (V4-Flash Q2_K_S, `--dev cpu`,
`INFR_DRAM_CACHE=12g` — 1904 expert slots of 2.75 MB, 5.24 GB, of 33 024 expert
blocks — `INFR_PAGER_STATS`, `INFR_PAGER_TRACE`; 2026-11-17, the box shared with
another session's GPU tests). Per-block read counts come from the pager trace,
whose expert pool records every pin; a layer-major prefill ends at the pool's
last demotion, so its reads are separable from the decode's. Before the first
run the expected volume was at most about 87 GB (130 rows of 6-of-256 routing,
if routing were uniform: about 244 experts a layer), about 83 s at the 1.05 GB/s
this drive gave in 2026-11-16's bench.

| run | prompt, chunks         | order       | expert reads in the prefill                 | prefill  |
| --- | ---------------------- | ----------- | ------------------------------------------- | -------- |
| 1   | 131 tok, 80 + 50       | layer-major | 16 881 (46.5 GB), 1 each                    | 104.3 s  |
| 2   | 69 tok, 32 + 32 + 4    | layer-major | 13 122 (36.1 GB), 1 each                    | 98.96 s  |
| 3   | 69 tok, 32 + 32 + 4    | chunk-major | 20 342 (56.0 GB) with the last token's pass | 91.59 s  |
| 4   | 69 tok, as 3, after it | layer-major | 13 122 (36.1 GB), 1 each                    | 114.89 s |

Run 1's prefill time is the sum of its span executes: the watchdog stopped it in
the decode (available memory reached the 12 GB floor), so its counters were not
printed; the trace up to then holds the whole prefill. Routing is far from
uniform: 131 tokens touch about 131 of 256 experts a layer. Before run 3, the
per-(layer, chunk) expert sets in run 2's trace, replayed chunk-major through a
model of the pool, predicted 19 983 prefill reads (24 741 for run 1's prompt:
68.1 GB, unrun); run 3 read 20 342 including the last prompt position's pass
(774 pins), so the model holds: 1.55 times run 2's reads.

**But it was not faster on these short prompts.** Chunk-major took 91.6 s
against 99.0 and 114.9 s layer-major. Per read (2.75 MB, four lanes),
chunk-major spent 13.7 ms of read time and layer-major 22.2 ms (run 4: 307.5 s
for 13 851 reads; run 3: 278.5 s for 20 342). The likely reason, not
established: reads are buffered, and chunk-major's second and third chunks
re-read blocks it read seconds before, which the OS file cache (about 27 GB of
standby between runs) still held, while every layer-major read is a block's
first. Its non-wait time was also higher, 16.0 s against 8.8 s (129 span graphs
against 3), not profiled. At the default chunk height (1024) the order only runs
for a prompt of more than one chunk, which runs 5 to 7 below measured. The first
decode-loop pass after runs 2 to 4's layer-major prefill missed 729 of its 774
expert pins (run 4), before the last-row experts were kept
(`deepseek-v4-prefill.md`, "Residency hints"). Decode after run 2's prefill: 6
tokens in 11.08 s.

**The decisive case: a prompt of two default-height chunks** (same setup, with
the last-row keep; a fixed 66-token English passage repeated 21 times and a
question, 1443 tokens, so chunks of 1024 and 418; `--max-new 4 --ctx 2048`;
`INFR_LAYER_MAJOR=0` for chunk-major). Predicted before each run: layer-major 20
000 to 32 000 expert reads (55 to 88 GB) and 190 to 280 s, from runs 1 and 2's
routed share and per-read wall time; chunk-major, from run 5's trace replayed
chunk-major, 39 314 prefill reads (108.2 GB) and about 280 to 310 s.

| run | order                | expert reads in the prefill | prefill             | min available |
| --- | -------------------- | --------------------------- | ------------------- | ------------- |
| 5   | layer-major          | 23 292 (64.1 GB), 1 each    | 206.83 s            | 20 295 MB     |
| 6   | chunk-major          | 24 524 when stopped         | over 235 s, stopped | 11 501 MB     |
| 7   | layer-major, after 6 | 23 292 (64.1 GB), 1 each    | 195.16 s            | 20 153 MB     |

Run 6's watchdog stopped it at 11.5 GB available, 235 s in, with its first chunk
done (209.5 s, more than either layer-major run's whole prefill) and 11 of the
second chunk's 43 layers; at the rate of those 11 the rest would have taken
about 75 s more, about 310 s in all, as predicted. So layer-major is at least
12% faster on a measured lower bound, about 1.5 times by the estimate: the order
stays on for chunks this tall. Read time against waiting: run 5 waited 113.2 s
of 214.9 (prefill and decode), run 7 100.5 s of 207.6; the rest, about 100 s, is
compute, mostly the 1443 rows' expert GEMMs (`INFR_PROF_OPS`: `Op::MoeFfn` 81%
of a 1024-row span's time, its wave of pins included). The first decode-loop
pass hit 470 of its 774 expert pins in both (304 misses, against 729 before the
keep). Decode: 4 tokens in 8.09 s (run 5) and 12.45 s (run 7).

**What the slowness of the short prompts was.** Not the span graphs: the
synthetic file prefills 512 tokens in 229.3 ms chunk-major and 230.8 ms
layer-major in 32-row chunks (16 graphs against 80, `dsv4_cpu_fixture_bench`,
release), so a span's build, compile and execute setup cost about nothing, and
nothing was changed there; the 16.0 s against 8.8 s of non-wait time in runs 4
and 3 stays unexplained (the box was shared). The file-cache explanation was
tested only indirectly: the pager now counts re-reads (`HostPagerStats::rereads`
and `reread_ns`, printed by `INFR_PAGER_STATS`), but the only re-reads in runs 5
and 7 are the decode's (1205, at 10.8 and 18.2 ms each against 15.8 and 13.5 ms
for first reads: no signal), and run 6 was stopped before printing. At the
default height chunk-major's second chunk took about 2.3 s a layer for about 300
reads (run 6's trace holds its first 7 layers: 2069 reads of 3339 pins), about 5
ms of wall time per read once a layer's compute (0.8 s at 418 rows) is taken
off, against layer-major's 4.6 ms of waiting per read: a sweep of most of the
experts does not fit the file cache, so its re-reads cost disk reads, which the
32-row chunks' sweeps (about 20 GB each) did not need to be. Inferred from those
timings, not measured per read.

### DeepSeek-V4-Flash Q2_K_S

Entry dated 2026-08-13, run 2026-11-16; Ryzen 9 9950X3D, 32 threads, 64 GB
Windows box, CPU backend. `ggml-org/DeepSeek-V4-Flash-0731-GGUF:Q2_K_S` (98.6
GB), a 5-token prompt, `--ctx 1024`:

| tree       | cache           | prefill (5 tok) | decode        |
| ---------- | --------------- | --------------- | ------------- |
| `879a8677` | 12g             | 147.09 s        | 123338 ms/tok |
| this fix   | 12g             | 16.21 s         | 1284 ms/tok   |
| this fix   | default 21.6 GB | 16.03 s         | 1199 ms/tok   |

At 12g the cold prefill first reads every whole weight once: 7.6 GB, 4.8 s of
summed read time.

The decode figure is the run's average over 9 to 10 tokens, the first included.
The 48-token default run measured 815 ms/token as the 21.6 GB arena warmed
(72.8% expert hits). At 12g a decode token reads 0.805 GB, at the 1.05 GB/s the
drive's four concurrent positioned reads reach.

Recorded 2026-11-16, with the run itself:

**It runs.** `ggml-org/DeepSeek-V4-Flash-0731-GGUF:Q2_K_S` (98.6 GB) generates
coherent text on the CPU backend of the 64 GB Windows box, through the host
weight arena:
`INFR_DRAM_CACHE=12g infr run ggml-org/DeepSeek-V4-Flash-0731-GGUF:Q2_K_S "Hi" --dev cpu --temp 0 --max-new 9 --ctx 1024 --no-think`
printed `Hi! How can I help you today?`, and the default budget (no
`INFR_DRAM_CACHE`) counted from one to twenty-three in words for "Count from one
to forty in words." with `--max-new 48`. Those are the only two prompts run.

**Speed, before and after 2026-11-16's fixes** (CPU, Ryzen 9950X3D, 32 threads,
the box has a Samsung SSD 980 1TB and a KINGSTON SNVS1000G; which one holds the
HF cache was not checked). The table is above.

**Where a decode token's time went.** Before: every expert bank was ONE block of
704.6 MB, so a routed expert dragged in its whole bank; 4 forward passes read
336.11 GB of banks (477 reads) plus 24.83 GB of dense weights, which the
proportional budget split had left few slots, at about 0.70 GB/s — about 90 GB
per token. After (12g, tokens 2-9): 292.5 expert reads of 2.75 MB a token, 481.5
expert hits (62%), no dense reads at all (every whole weight resident, 0
evictions), 0.84 s a token waiting on residency and about 0.31 s of compute. The
disk-bound estimate — the per-token expert bytes at the drive's measured four
concurrent-read rate (a standalone positioned-read bench) — is 0.77 s, plus
compute 1.08 s against 1.15 s measured.

## Kernel and model baselines

### Qwen3-1.7B pp512 and decode

Entry dated 2026-11-14, re-measured 2026-11-15; Windows CPU, 16 threads,
`INFR_PROF_OPS=1` on one warm pp512 forward of the final build:

- Qwen3-1.7B pp512: 435.4 ms in total. The 2048×6144 Q4_K gate/up GEMMs 138.17
  ms (2467.3 µs/call, 12.86 GFLOP each, about 5.2 TOPS int8), `Attention` 77.63
  ms (2772.4 µs/layer), the 2048×2048 Q4_K Linears 53.02 ms, the Q6_K `ffn_down`
  43.68 ms, `GatedAct` 18.17 ms.
- LFM3-1.7B measured 399.4–444.8 ms over three forwards in the same window (the
  box was shared); the 2048×7680 gate/up took 148.70–165.23 ms of it.
- Qwen3-1.7B tg128: 56.72–56.83 t/s against llama.cpp's 59.88–60.24.
  Single-threaded it is level: 31.66 against 31.82 tg32.
- **Attention.** Single-threaded on a Qwen3 pp512 layer (34.49 ms): taking the
  `exp` out left 32.62 ms, taking the PV accumulation out as well left 20.37 ms,
  so the q·k dots and their bookkeeping are about 60% and PV about a third
  (measured with the PV chunking in place, which changed nothing and was
  declined).
- A fresh process's first forward pays the mmap page-in: single-thread pp512
  first rep 70.37 t/s against 118.05–118.16 warm; about 3 s on Qwen3-1.7B
  whatever the thread count (16 threads, pp64 first rep 20.18 t/s against
  1076.55-1096.52), so the soft faults serialize. `infr bench` pp runs no longer
  show it (the warmup is the timed prompt itself; Qwen3-30B-A3B's first pp512
  rep 417.37 against 415.36-418.04), but a real first request does. The CPU
  bench's warmup is now a whole timed rep, so a MoE model's first tg rep no
  longer pays for experts the one-token warmup never routed to (Qwen3-30B-A3B
  tg64 reps 3.68, 26.24, 25.24 and 3.66, 27.58, 27.68 before; 26.53, 27.02,
  27.20 and 27.32, 27.43, 27.17 after).
- Under a restricted affinity the spin pool's CPU-set placement
  (`infr_plat::cpu::spread_placement`) stays inside it: `start /affinity 5` ran
  Qwen3-1.7B on two threads, logical processors 0 and 2 at 98.46-100% and 1, 3
  and 30 at 0-5.97% (`typeperf`).

#### Considered and declined, prefill and thread placement

Recorded 2026-11-15, with the measurements above:

**Considered and declined, with what was measured (2026-11-15):**

- **Several 8-row groups per GEMM task with a 64-token block** (each task packs
  four groups into thread-local scratch and walks token blocks across them, so
  activations come from L2 rather than L3): LFM3 pp512 forward 389.3, 390.4 and
  398.7 ms against 396.4, 398.1 and 399.7 without, interleaved. Within the
  window's noise once the threads were pinned; not kept.
- **Attention's PV accumulated in 64-element register chunks across the keys**
  (the same FMA chain per element): 2797.1 to 2909.5 us per layer, no gain.
- **Eight keys per `dot_n` in attention instead of four**: 20.37 to 20.86 ms on
  the single-thread layer with `exp` and PV removed, no gain.
- **`SetThreadIdealProcessorEx` as the placement**: Qwen3-1.7B pp512 reps
  1074.94, 930.14, 748.02, 761.68, the same decay as no placement (1072.52,
  991.43, 765.08, 750.60), against 1096.27-1152.17 with one fixed core per
  thread.
- **One fixed core per thread (hard affinity), the first version of the
  placement**: no faster than the CPU-set placement that shipped (one window:
  Qwen3-1.7B pp512 1099.74-1159.29 against 1115.18-1147.24, LFM3-1.7B
  1212.47-1267.58 against 1212.27-1262.83), it overrode a restricted process
  affinity, and every pool took the same cores, so two concurrent `-t 4` benches
  ran at 218.77-225.92 t/s each against 392.25-412.41. The fallback the review
  proposed, a group-affinity mask of first siblings, was not built, since CPU
  sets held the rate.

### Expert dots through the shared decoders

Entry dated 2026-11-14; warm `tg64` reps on the Windows box. Routing the four
hand-written Q4_K/Q5_K/Q6_K/Q8_0 expert decoders through `factor_block` +
`expand_factored`:

- ERNIE-4.5-21B-A3B: 12.13–12.19 t/s against 24.75–25.68 hand-written.
- Qwen3-30B-A3B: 10.33–10.89 against 26.20–26.88.
- A single-thread microbenchmark (since deleted): the shared Q4_K decode 78–79
  ns/block against 52–55 hand-written; Q6_K 79–82 against 105–108.

### ERNIE repack budget

Entry dated 2026-11-14; Windows CPU. Old build (HEAD `62f85532`): warm pp512
78–89 t/s at the default budget against 115–125 at `repack_mb=0`, with
`Op::MoeFfn` at 155 ms/layer against 82 ms. The new build measures the same
either way: 449–463 t/s both, two pairs interleaved.

The only thing the budget changed on ERNIE was whether the dense Q6_K packs were
kept (the MoE split gate/up never used a pack); the MoE GEMMs it slowed then
allocated a few dozen buffers per 8-row group per call
(`vec_dot_q4k_batch8_ilv_vnni`, blocks of 20 KB and more, above the heap's
low-fragmentation sizes) and faulted fresh pages for each stage buffer. Those
allocations are gone and the Q6_K pack cache was removed, so the plausible
mechanism (heap behaviour under the retained packs) can no longer be tested on
the current code.

Sampled with `typeperf` over each whole run (model load included), the old build
averaged 353% user CPU at the default budget and 493% at 0, of the 1600% its 16
threads could use: it was mostly waiting, not computing. Kept as a surprise, not
a bug.

### Qwen3 decode through `bytes_to_f32`

Entry dated 2026-11-14. ERNIE and Qwen3 decode ran 3.4–3.5× slower while every
non-factored expert dtype dequantized per row through `bytes_to_f32`.

### Dense CPU prefill and decode against llama.cpp

Pre-fix baseline, 2026-11-14, for the post-fix table below.
`LFM3-1.7B-Q4_K_M.gguf`, `infr bench` against `llama-bench` (llama.cpp
`5676dfbe0`), with the CPU 1–3% busy before each run (`typeperf`); no other
session was asked to pause:

| device           | infr pp512 | llama.cpp pp512 | infr tg128 | llama.cpp tg128 |
| ---------------- | ---------: | --------------: | ---------: | --------------: |
| CPU (16 threads) |      565.5 |         1082.25 |       51.3 |           60.43 |

Every infr CPU pp512 mean includes a cold first rep near 160 t/s (the mmap
page-in of
[`cpu-prefill-decode-remaining`](../backlog/cpu-prefill-decode-remaining.md)).
Profiled on 2026-11-15 with `INFR_PROF_OPS=1`.

**What the profile pinned on LFM3, now fixed:** the CPU `Op::ShortConv` took
4130.8-4279.0 us per layer per pp512 chunk, 53.70-55.63 ms of a 661.6-665.1 ms
warm forward, in serial index arithmetic around a scalar conv; it now takes
389.8-435.3 us (CHANGELOG). The rest is not LFM3-specific: Qwen3-1.7B Q4_K_M, a
dense model of the same width, trails by about the same ratio on the CPU (pp512
742.9 best warm rep against 993.53; tg128 49.6 against 56.64).

2026-11-15; Windows CPU, two interleaved rounds of four reps:

| Model, run       | infr t/s                            | llama.cpp t/s                       |
| ---------------- | ----------------------------------- | ----------------------------------- |
| LFM3-1.7B pp512  | 1226.86–1251.96 and 1069.51–1206.10 | 1135.79–1193.56 and 1112.89–1159.61 |
| LFM3-1.7B tg128  | 59.36 and 59.62                     | 53.95–61.40                         |
| Qwen3-1.7B pp512 | 1078.38–1111.61 and 1026.68–1143.06 | 1128.14–1141.88 and 1120.53–1151.13 |
| Qwen3-1.7B tg128 | 56.83 and 56.72                     | 59.88–60.24                         |

### aarch64 `dotprod` against scalar

2026-11-19, GitHub-hosted `macos-15` (Apple Silicon) runners, release; CPU
backend, so no device driver (see [`math.md`](../internals/math.md)).
`kernel_speed_by_tier`, `ns/row`, two runs:

| Kernel     | run 1 scalar | run 1 `dotprod` | run 1 speed | run 2 scalar | run 2 `dotprod` | run 2 speed |
| ---------- | -----------: | --------------: | ----------: | -----------: | --------------: | ----------: |
| q4k        |        450.9 |            81.3 |       5.54× |        551.6 |            72.3 |       7.63× |
| q6k        |       1546.8 |            86.5 |      17.88× |       2112.0 |            91.8 |      23.00× |
| q8_0       |         74.8 |            61.4 |       1.22× |        127.9 |            87.4 |       1.46× |
| q4k_batch  |        196.5 |            76.6 |       2.57× |        312.8 |           103.0 |       3.04× |
| q6k_batch  |        237.5 |            51.5 |       4.61× |        284.6 |            56.0 |       5.08× |
| q8_0_batch |         85.6 |            50.8 |       1.68× |         95.2 |            74.8 |       1.27× |

Whole model, Qwen3-0.6B Q4_K_M, medians in t/s (`scalar` =
`INFR_CPU_MAX_TIER=scalar`, `uncapped` = the `dotprod` tier):

| Test  | `scalar` rounds     | `uncapped` rounds     | Medians        | Ratio |
| ----- | ------------------- | --------------------- | -------------- | ----: |
| pp512 | 51.39, 54.07, 61.94 | 88.26, 101.80, 105.04 | 54.07 → 101.80 | 1.88× |
| tg64  | 5.88, 8.45, 10.58   | 63.76, 78.30, 72.10   | 8.45 → 72.10   | 8.53× |

So Qwen3-0.6B Q4_K_M decodes about 8.5× faster than scalar and prefills only
about 1.9×; pp512 is about 100 t/s on those runners
([`aarch64-cpu-kernels`](../backlog/aarch64-cpu-kernels.md)).

### Paired A/B deltas

2026-11-17, Windows, native builds (`docs/internals/math.md`), eight rounds of
three reps, three binaries interleaved per round:

- `head` against `main`, gemma-3-1b pp512: −12.1 t/s (−2.1%), below in 7 of 8
  rounds.
- `after5` against `main`, Qwen3-1.7B pp512: +6.7 t/s (+0.6%), below in 2 of 8.
- `after5` against `main`, gemma-3-1b pp512: +1.6 t/s (+0.3%), below in 5 of 8.
- Baseline builds: gemma-3-1b pp512 −4.0 t/s (−1.1%), below in 5 of 8;
  Qwen3-1.7B pp512 −1.5 t/s (−0.4%), below in 6 of 8.

### Baseline-build op times and whole-model gains

Qwen3-1.7B Q4_K_M pp512 per-op profile (`INFR_PROF_OPS=1`, the last of two reps,
16 threads, three alternations; [`math.md`](../internals/math.md)):

- `Attention` per call: baseline build 39.0–40.3 ms before and 3.09–3.19 ms
  after; native 2.90–3.10 (`origin/main`) and 2.93–3.14 (this branch).
- `WriteKv`: baseline 744–794 µs before and 128–142 after; native 202–224 before
  and 134–139 after.

Whole-model, median paired gain of the baseline build: Qwen3-1.7B prefill
+207.9% (3.1×), gemma-3-1b prefill +54.9% (1.55×), reference-mode decode +90.5%
(1.9×).

### Activation split

2026-11-19 ([`cpu-activations.md`](../internals/cpu-activations.md), "Speed with
the exact sparse dot"). Medians −0.69% to +1.43% against `1b16e66b`, against an
A-against-A noise of up to 1.22%.

### Ternary-Bonsai-1.7B Q2_0 against llama.cpp

Recorded 2026-12-06, as the baseline for the CPU Bonsai work:

**Baseline, 2026-12-06** (Ryzen 9 9950X3D, 16 threads, `agent-lock perf`,
`Ternary-Bonsai-1.7B` `Q2_0_g64`, infr `b8b45814` `--ngl 0`, against
`llama-bench -ngl 0` from `ref/llama.cpp` `5676dfbe0` ("up") and the fork
`ba8becb` ("fork"); two rounds, tools alternated):

| Shape       |          infr |            up |          fork |
| ----------- | ------------: | ------------: | ------------: |
| pp512       | 244.8 / 240.9 | 379.4 / 379.9 | 374.7 / 364.1 |
| pp8         | 191.5 / 188.7 | 306.1 / 317.7 | 310.0 / 296.2 |
| tg128       |   45.5 / 45.3 | 129.5 / 122.4 | 126.5 / 124.6 |
| tg64@d4096  |   13.1 / 13.0 |   56.4 / 59.1 |   58.5 / 60.2 |
| tg64@d16384 |   3.72 / 3.65 |   23.8 / 23.7 |   24.8 / 24.1 |

infr's prefill at depth was **not** measured in this run: the
`infr bench --ngl 0` of the time ignored `-d` for prefill, so its `pp@dN`
figures were depth-0 runs and were discarded (llama.cpp's were up 280.2 / 311.1
and fork 309.6 / 294.9 at pp512@d4096, up 201.1 / 197.4 and fork 202.2 / 195.4
at pp512@d16384, up 100.0 / 100.8 and fork 119.8 / 126.8 at pp4@d4096, up 32.4 /
33.3 and fork 43.8 / 42.7 at pp4@d16384). The CPU bench now fills `-d` for
prefill and `--pg`, so the prefill-at-depth and 32768 cells can be taken; any
CPU `pp@dN` or `pg@dN` figure recorded before that change was taken at depth 0.
The `tg64@d32768` run was stopped after 44 minutes in infr's first rep (the old
tg arm prefilled the depth as its timed prompt; it now warms the depth untimed,
once per rep).

### `target-cpu=native`

Ryzen 9 9950X3D; date not stated in the source (`setup.md`). Qwen3-0.6B on
`--dev cpu`: ~380 → ~580 tok/s prefill and ~48 → ~61 tok/s decode.

## A spin pool kept across requests

Entry dated 2026-11-15; Windows CPU, ERNIE-4.5-21B-A3B Q4_K_M, three interleaved
rounds of six warm requests, prompt time in ms:

| Arm                      | Round 1     | Round 2     | Round 3     |
| ------------------------ | ----------- | ----------- | ----------- |
| pool kept                | 208.9–222.8 | 197.4–212.7 | 205.0–219.0 |
| pool rebuilt per request | 178.0–207.3 | 183.5–200.9 | 184.1–207.5 |
| whole backend rebuilt    | 184.4–199.7 | 182.7–200.1 | 185.2–201.9 |

The kept pool is about 10% slower, spread over every op. The cause was not
found, so each generation ends with `CpuBackend::release_pool`.

## CPU kernel speed and SIMD format coverage (2026-12-30)

Landed from the CPU kernel speed and format coverage wave (S4 `34f67f38a` and S5
`38ad3d184` are measured in "AVX-512 F16 dots and bit-identical op fusion,
measured (2026-12-25)" above):

- **Bonsai `Q2_0` zero-alloc register unpack (`1705b41a9`):**
  `crates/infr-cpu/src/kernels/ternary.rs` unpacks 2-bit codes in registers via
  shift, mask, and `pshufb`, eliminating the two per-row heap `Vec` allocations
  in `q2_0_expand_codes` (bit-identical against scalar).
- **256-bit `avxvnni` tier and remaining Bonsai formats (`7092ebc89`):** added a
  256-bit `avxvnni` (`vpdpbusd`) dispatch tier (`crates/infr-cpu/src/simd.rs`)
  for CPUs without AVX-512 plus AVX2 and AVX-VNNI register-unpack kernels for
  `TQ2_0`, `TQ1_0`, `PTQ1_0`, `Q1_0`, and `PQ1_0` (`kernels/ternary.rs`,
  bit-identical against scalar).
- **Bonsai x86_64 cross-block vector accumulators & 4-token tiling:** replaced
  per-32-element horizontal reductions in `Q2_0`, `PQ2_0`, `PTQ1_0`, `Q1_0`, and
  `PQ1_0` (`kernels/ternary.rs`, `ternary/base3.rs`, `ternary/onebit.rs`) with
  cross-block `f32` vector accumulators (`__m256` on AVX2/AVX-VNNI, `__m512` on
  AVX-512BW/AVX-512 VNNI) reduced once per row, plus 4-token L1-resident batch
  tiling across all seven ternary/Bonsai kernels (keeping batch vs. single-token
  bit-identical and holding the five `Q8x32` families to an analytical `f32`
  summation tolerance against scalar). Measured ABBA under `gatr perf` on Ryzen
  9 9950X3D (Linux, `infr --config /dev/null bench --dev cpu MODEL -r 3`, `-r 2`
  on 27B):

| Model                          | Tier                   | Bench | Base (A mean)        | Cross-block (B mean) | Gain            |
| ------------------------------ | ---------------------- | ----- | -------------------- | -------------------- | --------------- |
| Ternary-Bonsai-2-2B `Q2_0`     | default (AVX-512 VNNI) | pp512 | 170.6 (171.8, 169.4) | 321.4 (321.2, 321.5) | +88.4% (1.88×)  |
| Ternary-Bonsai-2-2B `Q2_0`     | default (AVX-512 VNNI) | tg128 | 66.25 (66.5, 66.0)   | 70.00 (70.3, 69.7)   | +5.7%           |
| Ternary-Bonsai-2-2B `Q2_0`     | `avx2` (AVX-VNNI)      | pp512 | 178.1 (178.7, 177.5) | 285.1 (285.0, 285.2) | +60.1% (1.60×)  |
| Ternary-Bonsai-2-2B `Q2_0`     | `avx2` (AVX-VNNI)      | tg128 | 66.55 (67.4, 65.7)   | 69.25 (68.8, 69.7)   | +4.1%           |
| Ternary-Bonsai-8B `Q2_0_g64`   | default (AVX-512 VNNI) | pp512 | 41.3 (41.3, 41.3)    | 85.95 (86.2, 85.7)   | +108.1% (2.08×) |
| Ternary-Bonsai-8B `Q2_0_g64`   | default (AVX-512 VNNI) | tg128 | 23.95 (24.1, 23.8)   | 25.10 (25.5, 24.7)   | +4.8%           |
| Ternary-Bonsai-2.5-27B `PQ2_0` | default (AVX-512 VNNI) | pp512 | 10.1 (10.1, 10.1)    | 21.15 (21.1, 21.2)   | +109.4% (2.09×) |
| Ternary-Bonsai-2.5-27B `PQ2_0` | default (AVX-512 VNNI) | tg128 | 6.8 (6.8, 6.8)       | 7.15 (7.2, 7.1)      | +5.1%           |

Optional repacked weight layout and fork benchmarks stay in
[`bonsai-cpu-speed`](../backlog/bonsai-cpu-speed.md).

- **`IQ4_XS` AVX-512 VNNI tier (`133fdf18f`):** extended
  `crates/infr-cpu/src/kernels/iq4xs.rs` past AVX-512BW with a bit-identical
  AVX-512 VNNI dot-product tier.
- **aarch64 `Q4_K` multi-row NEON tiles and 49-family NEON wave (`a424f38bd`,
  `3cb209d67`):** replaced the row-by-row `Q4_K` 2-/8-row fallbacks on aarch64
  with multi-row NEON `dotprod` tiles (`kernels/neon.rs`, `q4k.rs`), and added
  NEON coverage across all 49 quantized families (`Q5_K`, `block32` including
  `MXFP4`/`NVFP4`, `Q3_K`/`Q2_K`/`IQ4_XS`, all 7 `IQ1`/`IQ2`/`IQ3` grid formats,
  ternary/Bonsai formats) plus ARMv8.0-A NEON 8-lane `f32`/`f16`/`bf16` dots
  (`kernels/neon/dots.rs`), verified bit-identical under
  `qemu-aarch64-static -cpu max`. The prefill profile on a Mac is K1 of
  [cpu-packed-prefill](../plan/cpu-packed-prefill.md); the other quiet-Mac host
  checks (`b0dbceea` scale hoist, `measure_math_against_std`) and
  toolchain-blocked `i8mm` remain in
  [`aarch64-cpu-kernels`](../backlog/aarch64-cpu-kernels.md).
- **Grid formats, `avxvnni` and routed experts (2026-12-30, not timed):** the
  seven `IQ1`/`IQ2`/`IQ3` formats have AVX2, AVX-VNNI and AVX-512 VNNI group
  dots (`kernels/iquant/x86.rs`, `1dd49bbef`) and expand into per-thread scratch
  instead of a `Vec` per row; 256-bit `avxvnni` covers the K-quant, `block32`,
  FP4, `IQ4_XS` and `Q2_0` dots too (`5ce3ba3d3`); and a routed expert in one of
  the 18 non-affine block formats decodes span by span on the stack
  (`dequant_dot_rows` over `dequant_codebook_into`, `5bc1a5176`) instead of
  widening the whole row. The results are bit-identical to scalar, except
  `Q2_0`'s, which keeps the tolerance above. Timings are open in
  [`cpu-next-isa-tiers`](../backlog/cpu-next-isa-tiers.md).
