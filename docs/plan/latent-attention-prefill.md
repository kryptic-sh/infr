# Latent attention's prefill, tiled over rows and keys

**Status:** accepted 2026-12-27. S0 is done: the tile fits, and the matrices go
first. The first work on the RX 9060 XT after v0.11.0.

Latent attention (`Op::Mla`: `deepseek2`, `deepseek32`, `mistral4`, and
GLM-4.7-Flash, which is a `deepseek2` file) is the largest gap to llama.cpp on
that card, and it grows with depth.

## What was measured

GLM-4.7-Flash `Q2_K` (`unsloth`), RX 9060 XT, Mesa RADV 26.3.1, 2026-12-27, t/s.
infr is `36863a1bf`, measured before it was rebased to land; llama.cpp is
`db11654`. `infr bench <gguf> --dev Vulkan0 <cell>` against
`llama-bench -ngl 99 -dev Vulkan0 <cell>`, `-r 3`, two runs a tool, alternated,
under `gatr perf` at a 1-minute load below 1.

| Cell                     | infr         | llama.cpp        | infr/llama |
| ------------------------ | ------------ | ---------------- | ---------- |
| `-p 512 -n 0`            | 65.29, 65.01 | 1906.77, 1906.19 | 0.034      |
| `-p 2048 -n 0`           | 91.45, 91.52 | 1899.09, 1898.64 | 0.048      |
| `-p 0 -n 128`            | 52.44, 52.73 | 116.40, 116.48   | 0.45       |
| `-p 512 -n 0 -d 16384` ¹ | 7.21         | 621.97           | 0.012      |

¹ one run a tool, infr with `-r 1`: its whole run took 831 s. Depth 32768 was
not run.

Per-op device time of the 512-token prefill at depth 0
(`INFR_PROF_OPS=1 INFR_PROF_OP_SHAPES=1`, `INFR_SUBMIT_DISPATCHES=64`, one
forward of 512 rows, 2026-12-26, on a build before the fix):

| Op                                  | ms   | share |
| ----------------------------------- | ---- | ----- |
| `mla_sg`, 47 layers                 | 7490 | 94.3% |
| experts (`expert_gateup`, `_down`)  | 370  | 4.7%  |
| everything else                     | 80   | 1.0%  |
| the whole forward                   | 7940 |       |
| llama.cpp's whole forward, from t/s | 269  |       |

At 32 rows a forward `mla_sg` is 54.5%, not 94.3%: the experts are dear in small
batches. **With attention free, the rest alone would give about 1140 t/s**, 0.6
of llama.cpp. So this plan closes most of the gap at depth 0, not all of it; the
experts are the next one (S6).

## Where the work goes

GLM: 20 query heads, latent rank 512, rotary part 64 (a key row is 576 wide),
per-head query 192 + 64, value 256. For 512 rows, one layer, in GFLOP:

| Step                                         | depth 0 | 16,384 keys |
| -------------------------------------------- | ------- | ----------- |
| absorb: `q_nope` (192) times `wk_b` (to 512) | 2.0     | 2.0         |
| project: output (512) times `wv_b` (to 256)  | 2.7     | 2.7         |
| core: scores over 576, values over 512       | 5.7     | 370.8       |

infr does the 10.4 GFLOP of depth 0 in 159 ms, 65 GFLOP/s. At 16,384 keys its
whole forward comes to at least 245 GFLOP/s for the core, llama.cpp's to at
least 21 TFLOP/s: a different kind of kernel, not a better constant.

**Why `mla.comp` is slow.** One workgroup serves one (row, head):

- every one of the 10,240 groups of a layer reads the whole cache, 371 GB of
  reads a layer at 16,384 keys; nothing is shared between rows or heads,
  although all 20 heads read the same keys;
- a barrier every `MLA_SG_KB` keys, with about nine multiply-adds a lane and key
  between them;
- `wk_b` and `wv_b` are applied one row at a time, in scalar f32 loops.

## How llama.cpp computes it

`src/models/deepseek2.cpp` and `build_attn_mha` (`src/llama-graph.cpp`), read at
`db11654`, not traced in a run:

1. `q_nope`, permuted to (192, rows, heads), times `wk_b`: one batched matrix
   multiply, 20 heads by all rows, on the file's own `Q8_0` weight.
2. `q_pe` goes through the ordinary rope; both parts are concatenated to a
   576-wide query a head.
3. The cache holds one 576-wide key row a token. The values are the first 512
   columns, a view of the same cache. **Its comment calls it MQA: 20 query heads
   over one key head.** It is `ggml_flash_attn_ext`, the kernel of every other
   model.
4. The 512-wide output times `wv_b`, again one batched matrix multiply.

By `get_fa_tuning_params_coopmat1` this shape takes the cooperative-matrix
kernel in tiles of 16 rows by 64 keys (the "flipped" one stops at a head of
256), with the query fragments held in registers, and, on RDNA4 at a head over
256, shared memory padded so that only 8 waves run at once: its comment says
that at 12 the compiler caps the registers at 128 and serializes the key loads.
That padding is worth a tuning parameter here.

## The candidates

| Candidate, 512 rows, one layer             | core at 16k         | bytes read at 16k | cache, all layers, 16k / 32k |
| ------------------------------------------ | ------------------- | ----------------- | ---------------------------- |
| today: `mla_sg`                            | 371 GFLOP           | 371 GB            | 0.85 / 1.68 GiB              |
| A: keys and values expanded a head, cached | 175 GFLOP           | half of C's       | **15.2 / 29.8 GiB**          |
| B: expanded one layer at a time, not kept  | 175 + 155 to expand | as A              | as today, + 330 / 650 MiB    |
| **C: flash over the latent cache, tiled**  | 377 GFLOP           | 23.5 GB (16 rows) | as today                     |
| D: a tiled `mla.comp` without matrix units | 377 GFLOP           | 23.5 GB (16 rows) | as today                     |

- **A is out:** the cache grows 18 times and no longer fits a 16 GB card.
- **B is out:** it saves about an eighth of the FLOPs at 16k, writes hundreds of
  MiB a layer to do so, and at every chunk again.
- **C is the proposal.** The smaller cache survives. New scratch is small: the
  absorbed queries (f16, 11 MiB) and the latent output (f32, 20 MiB), twice that
  at 1024 rows.
- **D is C's fallback** where there are no matrix units (S4).

The non-flash tier (`attn_qk`, softmax, `attn_pv`) is no candidate: it keeps a
score matrix, 660 MiB a layer at 16k in f32.

**What we have for C.** `attn_flash_own` at `HD_TILE=256`, `BM=16` is the
template: the output accumulators stay in registers, so shared memory is 588
bytes a query row whatever the head width, 9.4 KB a tile. Missing:

- a key width (576) apart from the value width (512); every attention kernel and
  `Op::Attention` have one `hd`, and the routes stop at 512;
- a value stride of 576: the values are a prefix of the key row;
- register pressure: a subgroup would hold 36 query and 16 output fragments of
  16 by 16, against 16 and 8 at a head of 256. A `WARPS_N` of 4 halves the
  output part, not the query's; staging part of the query in shared memory is
  the other way out. "What S0 found" has the answer: it fits.

`attn_flash_combine` already loops over the head width.

**The matrices.** `attn_k_b` and `attn_v_b` are `Q8_0` in the file and widened
to f32 at load, by name. For GLM that is 822 MiB in place of 218, and
`tensor_resident_bytes` still prices the file size ("small tensors"). Reading
them as `Q8_0`, as llama.cpp does, gives the memory back; f16 would be 411 MiB.

## What S0 found

RX 9060 XT, Mesa RADV 26.3.1, GLM-4.7-Flash `Q2_K`, 2026-12-28, device time of
one forward in ms, `mla.comp` as at `0318157fa` (`INFR_PROF_OPS=1`,
`INFR_SUBMIT_DISPATCHES=64`):

| Rows, depth | `mla_sg` | experts | the rest |
| ----------- | -------- | ------- | -------- |
| 512, 0      | 7466     | 374     | 74       |
| 1024, 0     | 11565    | 558     | 141      |
| 2048, 0     | 21036    | 928     | 326      |
| 512, 4096   | 10897    | 396     | 79       |

**The matrices are the cost at depth 0, not the core.** `mla_sg` over 512 rows,
one layer, scratch builds, two runs each:

| Build                        | ms           |
| ---------------------------- | ------------ |
| whole                        | 155.8, 159.9 |
| without the core loop        | 149.0, 153.6 |
| without the two matrix loops | 7.2, 7.1     |

So S1 is nearly the whole gain at depth 0, and S2 is the gain at depth.

**The tile fits with a `WARPS_N` of 4.** The 576/512 build of `attn_flash_own`
at `BM=16`, from RADV's shader statistics (not timed):

| `WARPS_N`, query      | VGPRs | spilled VGPRs | shared memory | waves a SIMD |
| --------------------- | ----- | ------------- | ------------- | ------------ |
| 2, held in registers  | 256   | 60            | 10,240 B      | 5            |
| 2, reloaded each time | 240   | 0             | 10,240 B      | 6            |
| 4, held in registers  | 240   | 0             | 13,312 B      | 6            |
| 4, reloaded each time | 192   | 0             | 13,312 B      | 8            |

S2 times the last two against each other. Twice the rows a forward cost `mla_sg`
1.55 and 1.82 times the time, so larger forwards pay a little even before the
core is tiled.

## Slices

Each lands behind `mla.route` (a new tuning parameter), off until its accuracy
case and its timing are in; `mla.comp` stays as the reference and the fallback.
Every slice reports `pp512` at depth 0, 16,384 and 32,768.

- **S1. Three steps in place of one.** Lower `Op::Mla` as absorb (with the
  query's rope), core and project. Absorb and project become matrix multiplies
  of all rows a head; the core is `mla.comp` built to start from an absorbed
  query. No change of `Op`, so CPU and Metal are untouched. The multiplies read
  the file's `Q8_0`, so that part of S3 moves here and no f32 path is built only
  to be deleted. The kernel is a build of `native_gemm_warp` that takes the
  heads as a third dimension of the grid, two dispatches a layer. Declined: one
  dispatch a head and matrix on today's build, 40 a layer, each with an offset
  into the input and the output that the kernel does not have. Matrices of
  another type stay on `mla.comp`: DeepSeek-V2-Lite `Q4_K_M` has `Q5_0` and
  `Q4_K`, a slice of its own. _Accuracy:_ a case each for absorb and project
  against the emulated reference, with a planted transposed matrix, the classic
  porting fault here.
- **S2. The flash core (C).** The 576/512 build of `attn_flash_own`, split over
  the keys as today, with `attn_flash_combine`. Causal, no key bias, no wrapped
  ring; everything else stays on S1's core. _Accuracy:_ a new case in the
  `attn_flash` family with unequal widths and 20 heads over one, shallow and
  deep, plus a planted fault that reads the values at stride 512. It adds two
  roundings that `mla.comp` does not have, the query to f16 and the weights P to
  f16; the emulation models both. _Timed before its default flips:_ the RX 9060
  XT and the RX 7900 XTX under RADV, and the RX 9060 XT under AMD's Windows
  driver. The padding that limits the waves is a tuning parameter with a row per
  card.
- **S3. What stays widened.** S1's multiplies read `Q8_0`, but `mla.comp` still
  needs the f32 matrices wherever it runs: load the widened copy only for a
  model or card that takes that route, and price it in `tensor_resident_bytes`.
  _Accuracy:_ no value changes; a test holds the price to what is allocated.
- **S4. Cards without matrix units (D):** the same tile over shared memory, from
  `attn_nc_fa`, which stops at a head of 512. Timed on the Ryzen 5 7600's
  Raphael first, with GLM if the host memory allows and as kernel timings if
  not, then on the Xe1 and the MX550 with kernel timings and the synthetic case.
- **S5. Decode.** One row, 20 heads: the GQA fold puts the 20 heads of a token
  in the tile's rows, so the cache is read about once, not 20 times. By its
  rule, llama.cpp does not fold here (20 heads against a tile of 16 rows), so
  this may win outright. A replay for `Op::Mla` is a slice of its own after S1
  and S2, begun with the host time that a decode step costs without one.
- **S6. The experts,** as an item of its own
  ([`latent-attention-experts-prefill`](../backlog/latent-attention-experts-prefill.md)):
  370 ms of a 512-row forward against 269 ms for all of llama.cpp's.

`deepseek32` keeps S1's core until the flash kernel takes a key bias.

**The gate.** The tolerance table holds `Op::Mla` on two models
([`gpu-tolerance.md`](../testing/gpu-tolerance.md#running-it)):

- `glm47-flash-q2k` for cards with the room, and `synthetic-mla` for every card,
  whose planted mistakes CI runs on the CPU.
- Their rows were set on 2026-12-28 from today's kernel by the table's rule,
  GLM's from the RX 9060 XT alone. S1 and S2 are measured against them
  unchanged.

## Done when

`pp512` on the RX 9060 XT is at or above llama.cpp at 16,384 and 32,768 keys,
and at depth 0 no more than a tenth of the forward's device time is attention
(what is left there is S6), the gate holds on a `deepseek2` model, and no bound
was widened. What this establishes then moves to
[`models/deepseek.md`](../models/deepseek.md) and
[`kernel-tuning.md`](../kernel-tuning.md). It replaces the prefill half of
[the occupancy item](../backlog/deepseek-mla-occupancy-arm.md).
