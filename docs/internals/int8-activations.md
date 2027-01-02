# GPU int8 activations

Vulkan int8 activation quantization (`quant_q8.comp`): the cost of 32-element
int8 prefill activations, the routed-expert outlier split
(`quant_q8.experts_hi`), two int8 codes per activation (`gemm.mmq_lo`), and f16
subnormal activation scales. See [`cpu-activations.md`](cpu-activations.md) for
the CPU side and [`../testing/gpu-tolerance.md`](../testing/gpu-tolerance.md)
for the tolerance gate.

## What int8 prefill activations cost

Recorded 2026-11-15, when the int8 cooperative-matrix K-quant prefill GEMM was
measured on the RX 7900 XTX against infr's CPU reference, with llama.cpp
alongside:

The int8 coopmat K-quant prefill GEMM (`gemm_i8cm_kq`, in `CHANGELOG.md`)
quantizes activations to int8 per 32-element block, as llama.cpp's Vulkan
backend does on the same card, where the f16 coopmat GEMM rounded them to f16.
Measured on the RX 7900 XTX with `int8_prefill_accuracy`
(`crates/infr-llama/tests/`, ignored, a measurement): 6 windows of 512 tokens of
wikitext-2 `wiki.test.raw`, the second half of each scored (1530 positions),
every backend against infr's CPU reference (`kernels.cpu.reference`, f32
activations), on the exact tokens `llama-perplexity -c 512 --chunks 6` used
(llama.cpp `5676dfbe0`):

| Qwen3-1.7B Q4_K_M | KLD mean | KLD max |  top-1 |     PPL | cos mean |  cos min | max abs Δlogit |
| ----------------- | -------: | ------: | -----: | ------: | -------: | -------: | -------------: |
| infr CPU ref      |        0 |       0 |      1 | 16.3087 |        1 |        1 |              0 |
| infr int8 off     | 0.000003 | 0.00013 | 0.9987 | 16.3126 | 0.999999 | 0.999752 |         0.4452 |
| infr int8 on      | 0.001722 | 0.09546 | 0.9765 | 16.3407 | 0.999644 | 0.955304 |         6.5250 |
| llama.cpp Vulkan  | 0.001792 | 0.26817 | 0.9824 | 16.2741 |          |          |                |
| llama.cpp CPU     | 0.008603 | 0.28568 | 0.9529 | 16.2613 |          |          |                |
| _as dumped:_      |          |         |        |         |          |          |                |
| infr CPU ref      | -0.00024 | 0.00004 |      1 |         |          |          |                |
| infr int8 off     | -0.00024 | 0.00011 | 0.9987 |         |          |          |                |
| infr int8 on      | 0.001479 | 0.09518 | 0.9765 |         |          |          |                |

| SmolLM3-3B Q4_K_M | KLD mean | KLD max |  top-1 |    PPL | cos mean |  cos min | max abs Δlogit |
| ----------------- | -------: | ------: | -----: | -----: | -------: | -------: | -------------: |
| infr CPU ref      |        0 |       0 |      1 | 8.2465 |        1 |        1 |              0 |
| infr int8 off     | 0.000002 | 0.00008 | 0.9987 | 8.2475 | 1.000000 | 0.999988 |         0.1723 |
| infr int8 on      | 0.000730 | 0.01062 | 0.9863 | 8.2575 | 0.999871 | 0.993740 |         1.7175 |
| llama.cpp Vulkan  | 0.000328 | 0.01412 | 0.9863 | 8.2638 |          |          |                |
| llama.cpp CPU     | 0.002466 | 0.04499 | 0.9739 | 8.2610 |          |          |                |
| _as dumped:_      |          |         |        |        |          |          |                |
| infr CPU ref      | -0.00039 | 0.00001 |      1 |        |          |          |                |
| infr int8 off     | -0.00039 | 0.00001 | 0.9987 |        |          |          |                |
| infr int8 on      | 0.000335 | 0.01035 | 0.9863 |        |          |          |                |

llama.cpp's rows come from its `--kl-divergence-base` dumps, which keep each
row's log-probabilities only down to 16 nats below the top, so they carry no
logit cosine, and their PPL is llama.cpp's own `Final estimate` (a perplexity
read back from the clamped dump is biased low); its CPU backend quantizes
activations too (`q8_K`), hence its larger KLD.

**Scored here as the candidate against infr's reference, a dump's clamp biases
KLD low too, so llama.cpp's KLD only compares with the "as dumped" rows.** Every
token below the floor reads back at the floor, above its true log-probability
(the dumped row no longer sums to one), and the reference's mass down there
enters the sum with a negative sign. This is a property of how this test scores
a dump, not of llama.cpp's own `--kl-divergence` run, where the dump is the base
and terms below the floor are dropped. The test now also scores infr's logits
put through the dump's own encoding (`as_dumped`, the encoding
`perplexity.cpp`'s `log_softmax` writes): the reference against its own dump is
the bias alone, -0.00024 on Qwen3-1.7B and -0.00039 on SmolLM3-3B, which has
more tail mass below the floor. On that common footing infr's int8 prefill is
closer to the f32 reference than llama.cpp's Vulkan backend on Qwen3-1.7B (KLD
0.001479 against 0.001792) and level with it on SmolLM3-3B (0.000335 against
0.000328, and llama.cpp's row also carries its f16 KV cache and flash
attention). The "SmolLM3's KLD is twice llama.cpp's" reading of the raw rows
(0.00073 against 0.00033) was this bias, not the kernel. Per a reading of
llama.cpp `5676dfbe0`, not a measurement, the two kernels do the same thing: it
quantizes activations for every Q4_K and Q6_K matmul in both files, lm_head
included (`ggml_vk_mul_mat_q_f16`: `can_quantize_y` with no size or type
exception beyond `GGML_PREC_*` source precision, which these files do not set);
`quantize_q8_1.comp` is infr's `quant_q8` (32-element blocks, d = amax/127
rounded to f16 after quantizing with the f32 d, round to nearest, and, at the
time of this reading, f16 Σd·q; infr's stores the integer code sum now);
`mul_mmq_cm1.comp` scales each block's int32 dot in f32 with the same d·sc /
dmin·m terms and f32 accumulators. Nothing was changed in the kernel. Top-1 is
unaffected by the clamp (the top token is never clamped), and there infr trails
llama.cpp on Qwen3-1.7B, 0.9765 against 0.9824, and ties on SmolLM3-3B; not
looked into, and small next to the KLD ordering.

Against the f16 path, top-1 agreement with the reference falls from 0.9987 to
0.9765 / 0.9863 and perplexity rises by 0.17% / 0.12% (16.3126 to 16.3407,
8.2475 to 8.2575).

**Greedy continuations** (64 tokens after the first 256 tokens of each window,
the same decode GEMV either way; leading tokens shared, re-tokenized from text):
Qwen3-1.7B on/off 64, 12, 24, 10, 33, 33 (off against the CPU reference 20, 22,
56, 64, 45, 52); SmolLM3-3B on/off 8, 29, 64, 64, 13, 46 (off against the
reference 8, 7, 64, 25, 64, 50). Continuations split at near ties within a few
dozen tokens whichever prefill runs, the f16 path included; neither prefill
tracks the reference's greedy text better on these prompts.

**Tests that score it:** `gpu_seam_int8_prefill_tracks_cpu` (Qwen3-0.6B, f16 KV,
default path) holds the shipped prefill's logit cosine against the CPU reference
to 0.995 (measured 0.9984) and fails if the int8 GEMM did not run;
`gpu_seam_kv_formats_track_cpu` pins `gemm_i8cm_kq.enabled = false` so its
floors score the cache format alone (with the int8 GEMM its turbo2 case measured
0.9213 against a 0.93 floor). `seam_op_parity`'s
`kquant_linear_*_within_int8_bound` hold each K-quant Linear to a worst-case
bound of the activation quantization (worst observed 0.087-0.205 of it), and
`i8cm_kq_matches_its_decomposition` holds the kernel to its own decomposition.

## The routed experts' outlier quantizer

Measured 2026-11-25
([`tolerance-gate-blind-spots`](../backlog/tolerance-gate-blind-spots.md),
[`spilled-kv-prefill-chunk`](../backlog/spilled-kv-prefill-chunk.md) item 2 at
`3c15a6ad`, the owner's decision to keep int8 and fix the GPU's activation
quantizer). The question: which change to `quant_q8.comp` (as measured: one
scale per 32 activations, `amax/127`, the scale and block sum stored as f16, no
outlier handling; the sum is an integer today) removes the routed experts' share
of the error, and in particular Qwen3-30B-A3B's first rows (3.8e-2 shipped,
1.8e-5 with the routed experts on float).

### Diagnosis

**What the activations entering the expert GEMMs look like.** The CPU reference
(`kernels.cpu.reference`) computes the same activations in f32 the GPU's expert
GEMMs quantize: the gate/up input (the normed hidden state each routed pair
reads, what `quant_q8_gather` quantizes) and the down input (the gated
activation, what `quant_q8` quantizes). Dumped from Qwen3-30B-A3B's reference
run on the gate's three prompts (every position, every routed layer, every
routed pair), cut into 32-element blocks and run through each candidate
quantizer on the host (a scratch instrumentation of the reference's expert
banks, not committed):

| Rows                      | Blocks    | Blocks the outlier rule splits | The rest of such a block, shipped                        |
| ------------------------- | --------- | ------------------------------ | -------------------------------------------------------- |
| gate/up input, position 0 | 9,216     | 135 (1.47%)                    | quantized to 0, every element (relative error 1.000)     |
| gate/up input, position 1 | 9,216     | 0                              |                                                          |
| gate/up input, 2 on       | 961,536   | 11 (0.001%)                    | relative error 0.082                                     |
| down input, position 0    | 27,648    | 138 (0.50%)                    | 71% of the elements quantized to 0 (relative error 0.45) |
| down input, position 1    | 27,648    | 77 (0.28%)                     | 53% to 0 (0.34)                                          |
| down input, 2 on          | 2,884,608 | 2,778 (0.10%)                  | 35% to 0 (0.16)                                          |

"Splits" is the rule the build below applies: the block's largest magnitude more
than 16 times every other one. At position 0 every routed layer but the first
two and the last has exactly one such block in the gate/up input (Qwen3's
massive-activation dimensions, which RMSNorm leaves dominant at that position),
and all 31 other elements of it quantize to 0. Split, the rest of those blocks
is quantized to a relative error of 6.1e-3 (gate/up, position 0) to 7.2e-3
(down, position 0), the ordinary level. f16 storage of the scale is not the
problem: no gate/up block and 2.9% of the position-0 down blocks have a scale
below f16's normal range (134 of 2,884,608 from position 2 on), and an f32 scale
changes the rows' quantization error by at most 1.2%. ERNIE-4.5-21B-A3B (dumped
the same way) has more of them at position 0: 276 of 6,480 gate/up blocks (4.3%)
and 808 of 23,328 down blocks (3.5%) split, the rest of them quantized to a
relative error of 0.43 and 0.45 shipped; from position 2 on 0.025% and 0.11%.

**What each candidate does end to end.** The same scratch instrumentation made
the CPU reference round-trip each routed pair's two activations through a
simulated quantizer, everything else float, routing forced along the plain
reference's, scored against the plain reference as the harness scores a GPU run
(`measure_gpu_tolerance`'s prompts and columns). The shipped scheme reproduces
the RX 7900 XTX's `gpu-ub32-dense-float` (its routed experts int8, its dense
`Linear`s float) to within its run-to-run order: 314 against 280 selections
differing on Qwen3-30B-A3B, first rows 3.4e-2 against 3.8e-2; 226 against 192
and 1.1e-3 against 1.1e-3 on ERNIE.

| Scheme (both activations unless named)                          | Qwen3-30B-A3B: differ (widest) | forced KL worst / mean | first rows | ERNIE-4.5-21B-A3B: differ (widest) | forced KL worst / mean | first rows |
| --------------------------------------------------------------- | ------------------------------ | ---------------------- | ---------- | ---------------------------------- | ---------------------- | ---------- |
| shipped: 32-element blocks, f16 scale                           | 314 (1.2e-3)                   | 3.1e-3 / 1.7e-4        | 3.4e-2     | 226 (7.0e-4)                       | 6.7e-3 / 1.4e-4        | 1.1e-3     |
| (b) f32 scale                                                   | 337 (2.3e-3)                   | 2.4e-3 / 1.4e-4        | 3.2e-2     | 217 (7.6e-4)                       | 7.3e-3 / 1.5e-4        | 1.3e-3     |
| (c) 16-element blocks                                           | 272 (1.2e-3)                   | 7.9e-4 / 7.1e-5        | 9.4e-3     | 193 (7.0e-4)                       | 2.2e-3 / 1.2e-4        | 4.3e-4     |
| (c) 8-element blocks                                            | 188 (5.3e-4)                   | 6.0e-4 / 4.1e-5        | 3.4e-3     | 130 (7.7e-4)                       | 2.3e-3 / 6.3e-5        | 2.7e-4     |
| (a) the largest kept exact past 16x the next, f16 scale (built) | 312 (1.7e-3)                   | 2.1e-3 / 1.0e-4        | 2.5e-4     | 182 (5.8e-4)                       | 1.6e-3 / 9.3e-5        | 2.6e-4     |
| (a) the same past 8x                                            | 317 (5.8e-3)                   | 1.0e-3 / 7.6e-5        | 2.9e-4     | 174 (6.1e-4)                       | 7.4e-4 / 7.3e-5        | 1.6e-4     |
| (a) the same past 4x                                            | 291 (1.9e-3)                   | 1.7e-3 / 7.3e-5        | 2.7e-4     | 163 (6.7e-4)                       | 8.6e-4 / 6.6e-5        | 1.0e-4     |
| (a) the CPU's split (two kept, past 16x the third, own scale)   | 325 (1.2e-3)                   | 1.4e-3 / 9.9e-5        | 2.3e-4     | 181 (7.9e-4)                       | 1.2e-3 / 8.2e-5        | 1.8e-4     |
| (a) at 16x, gate/up input only                                  | 360 (1.7e-2)                   | 2.1e-3 / 1.3e-4        | 7.1e-3     | 232 (6.6e-4)                       | 1.6e-3 / 9.8e-5        | 2.5e-4     |
| (a) at 16x, down input only                                     | 307 (3.7e-4)                   | 1.3e-3 / 1.0e-4        | 1.3e-2     | 221 (9.8e-4)                       | 3.4e-3 / 1.4e-4        | 1.3e-3     |
| gate/up input int8 (shipped), down input float                  | 206 (4.8e-4)                   | 4.2e-4 / 4.0e-5        | 9.9e-3     | 135 (7.0e-4)                       | 4.1e-3 / 9.3e-5        | 1.0e-3     |
| down input int8 (shipped), gate/up input float                  | 282 (5.5e-4)                   | 2.4e-3 / 1.2e-4        | 6.8e-3     | 189 (8.2e-4)                       | 1.1e-3 / 6.5e-5        | 2.7e-4     |

What it says:

- **(b) does nothing.** An f32 scale and sum leave every column where the f16
  one has it (Qwen3-30B-A3B's first rows 3.2e-2 against 3.4e-2).
- **(a) removes the first-row defect, (c) only shrinks it.** Carrying a block's
  outlier exactly takes Qwen3-30B-A3B's first rows from 3.4e-2 to 2.5e-4 (the
  steady state's order) and lowers the forced KL (worst by 32% and 76%, mean by
  41% and 34%, Qwen3-30B-A3B and ERNIE); 16-element blocks leave 9.4e-3 and
  8-element ones 3.4e-3. Both activations need it: either one alone leaves
  7.1e-3 or 1.3e-2.
- **No candidate closes the routing gap.** The routers keep selecting
  differently at 163 to 360 selections, where the Float runs differ at 8 to 23
  (the first measurement): that gap is the int8 rounding of every ordinary
  block, and the most any candidate moves it is 8-element blocks (314 to 188 and
  226 to 130). The ratio is a secondary trade: 8x and 4x take a little more of
  the steady KL than 16x.

So (a) was built, at one outlier per block and the CPU's ratio of 16.

### What was built

The Vulkan tuning parameter **`quant_q8.experts_hi`**, on by default since the
owner's decision of 2026-11-26 ("On by default" below). It was built off and
measured that way; turn it off with
`--set kernels.vulkan.tune.quant_q8.experts_hi=false`,
`INFR_TUNE=quant_q8.experts_hi=false`, or `"quant_q8.experts_hi" = false` under
`[kernels.vulkan.tune]`.

- **`quant_q8.comp -DHI`** (`quant_q8_hi`, and `quant_q8_gather_hi` with
  `-DGATHER`): a block whose largest magnitude is more than `QUANT_Q8_HI_RATIO`
  (16) times every other one quantizes the rest on their own scale, rounded up
  to a value f16 holds exactly; the outlier keeps a code clamped to ±127 and its
  remainder in f32 goes to a fourth output, `hres` (one `vec2` per block: the
  remainder and the lane, written by the outlier's own lane and only for a block
  that splits). Such a block is marked by the sign bit of its f16 scale (a scale
  is never negative, so the bit is free). A block that does not split gets the
  plain build's bits.
- **`native_gemm_mmq_q4k` and `native_gemm_mmq_q6k` `-DACT_HI`** (the four
  resident expert tiles of each, `_xp_hi`, `_xp128_hi`, `_xp32_hi`,
  `_xp32w_hi`): each row reads its block's scale as the absolute value and, only
  where the sign bit marks the block split, loads its remainder and adds
  remainder × the weight at its lane after the block's integer dot and epilogue,
  read from the weight tile already in shared memory (`dl·q4 − mm` for Q4_K,
  `d·sc·(q6 − 32)` for Q6_K). A thread none of whose rows is marked takes a
  single branch per block.
- **The lowering** (`Op::MoeFfn`'s resident batched arm, `batched_ffn` and
  `run_bucketed_experts` in `adapter/lower/moe/batched.rs`): with the parameter
  on, a stage whose expert GEMMs all have an `ACT_HI` build (gate and up for the
  gate/up input, down for the down input) quantizes on the HI build and passes
  `hres` on. Another expert format keeps the shipped quantizer for its stage.
  The paged expert path (`execute_paged_moe`) quantizes on the plain quantizer;
  decode (`rows == 1`) stays on the float GEMVs; small-batch experts, resident
  or paged, with `rows > 1` on the formats `small_m_int8_dtype_ok` lists use the
  int8 `native_mmv_id_multi` id-GEMV (gated by `moe.int8_experts`, fixed
  `NATIVE_MMV_IDM_NR = 2` for now) on the plain quantizer; and every dense
  `Linear` is unchanged.

**Which models and kernels see it.** Only a routed-expert model's batched
prefill (a chunk taller than `moe.small_m` rows), with Q4_K or Q6_K expert banks
held resident: both files measured here, and any other Q4_K_M MoE file. Dense
models never reach the batched MoE arm, so they run exactly the shipped kernels
with the parameter on or off.

**Off is the path shipped before it.** Every SPIR-V module the tree built before
this change is byte-identical after it (913 modules compared by SHA-256; ten new
ones). `moe_ffn_batched_experts_hi_switch` (adapter tests) runs a batched Q4_K
`MoeFfn` with the parameter unset and set on and asserts the same built kernel
list, the `_hi` kernels and the same output bits, and set off, no `_hi` kernel
(it asserted the reverse while the parameter was off by default). The `gpu` and
`gpu-ub32` rows below reproduce the first measurement's (above) figure for
figure on both devices and both models, forced and unforced.

**Op-level tests** (`kq_gemm_tests.rs`, both GPUs, Khronos validation layer
clean): `quant_q8_hi_follows_its_rule` drives blocks with one massive value, two
in different blocks, a largest value exactly 16 times the next (does not split)
and just over it (splits), an all-zero block, a single non-zero value and two
equal largest values, through the plain, the HI and the gathered HI builds, and
asserts the split mark is set exactly on the blocks the rule splits;
`expert_gemm_hi_matches_its_decomposition` holds every Q4_K and Q6_K `ACT_HI`
tile to the f64 sum of its decomposition (asserted within 1e-5 of the absolute
term sum; the worst measured is 5.1e-7), with the carried lanes covering every
byte position of a packed word, and each row with a massive activation closer to
the f64 dot of the f32 activations than the plain GEMM by at least 10 times
(asserted; the least measured is 42 times). A row without an outlier is held to
the plain GEMM's output within the same 1e-5 of the term sum, not bit for bit:
the two builds may contract the epilogue differently. Every `hres` entry starts
as a stale value no block carries, so a GEMM that read an unmarked block's
remainder fails the decomposition. Red runs (2026-11-25, `Vulkan0`): with the
quantizer never setting the mark, all three tests fail (the rule test on the
mark, the decomposition and the adapter's switch test on the massive rows); with
the GEMMs reading every block's remainder, the decomposition test fails on the
stale value and the adapter test's massive rows come out NaN.

### Accuracy

`measure_gpu_tolerance` as in the first measurement (same machine, Mesa RADV
26.3.1, headless, native lanes, tuning rows on), the configurations
`DIAGNOSIS_CONFIGS` then added: `gpu-experts-hi` and `gpu-ub32-experts-hi` (the
parameter on, at the shipped chunk height and at 32 rows),
`gpu-dense-decode-float` (`kernels.vulkan.mmv_mw = false` then, the tuning
parameter `mmv_mw.decode_int8` pinned off now, which empties the int8 decode
set: a decode row's dense `Linear`s take the dequantizing GEMVs, a prefill chunk
keeps its int8 kernels, (d) below) and the two together. The kernel lists
(`INFR_TOL_ROWS=1`) show each configuration swapping exactly what it names:
`quant_q8_gather`, `native_gemm_mmq_q4k_xp32w` and `native_gemm_mmq_q6k_xp32w`
for their `_hi` builds plus `quant_q8_hi`; and the `native_mmv_mrow_*` decode
GEMVs for `native_q4k_rm2_reg_res`, `native_q6k_rm2` (and on ERNIE
`native_q6k_sg2_res`).

Each cell sums the three prompts (selections) or takes their worst; the CPU
production and Float rows are this run's and repeat the first measurement's.

Rerun 2026-11-25 after the remainder load changed (Speed below), with
`INFR_TOL_ONLY=gpu,gpu-experts-hi,gpu-ub32-experts-hi,gpu-dense-decode-float,gpu-moe-decode-float`,
forced and unforced, both devices, both models: the CPU production, `gpu`, the
two `experts-hi` and `gpu-dense-decode-float` rows reproduce the figures below
exactly, and `gpu-moe-decode-float` (the tuning parameter `mmv_mw.moe_float`,
(d) below) is added; it equals `gpu-dense-decode-float` in every cell.

ERNIE-4.5-21B-A3B, `Vulkan0` (8802 selections):

| Configuration                       | Forced: differ (widest) | Forced KL, worst / mean | First rows | Unforced: differ (widest) | Unforced KL, worst / mean | Unforced top-1 |
| ----------------------------------- | ----------------------- | ----------------------- | ---------- | ------------------------- | ------------------------- | -------------- |
| CPU production                      | 1003 (1.5e-2)           | 3.3e-2 / 2.1e-3         | 1.1e-2     | 1300 (1.6e-1)             | 1.1e-1 / 4.1e-3           | 315/326        |
| `gpu` (shipped)                     | 242 (1.7e-3)            | 3.6e-3 / 1.4e-4         | 1.2e-3     | 417 (6.5e-3)              | 1.4e-2 / 6.5e-4           | 324/326        |
| `gpu-ub32` (shipped)                | 247 (1.7e-3)            | 3.6e-3 / 1.3e-4         | 1.1e-3     | 429 (6.5e-3)              | 1.4e-2 / 6.2e-4           | 322/326        |
| `gpu-float-ub32` (Float)            | 18 (2.7e-5)             | 6.1e-6 / 5.9e-7         | 1.1e-6     | 61 (4.6e-3)               | 6.8e-3 / 7.5e-5           | 326/326        |
| `gpu-experts-hi`                    | 192 (9.3e-4)            | 8.8e-4 / 9.3e-5         | 2.4e-4     | 353 (5.8e-3)              | 1.8e-2 / 4.6e-4           | 325/326        |
| `gpu-ub32-experts-hi`               | 203 (7.5e-4)            | 6.0e-4 / 9.6e-5         | 2.4e-4     | 313 (5.8e-3)              | 8.7e-3 / 3.9e-4           | 326/326        |
| `gpu-dense-decode-float`            | 195 (8.7e-4)            | 3.6e-3 / 1.2e-4         | 1.2e-3     | 385 (9.1e-3)              | 1.5e-2 / 6.4e-4           | 324/326        |
| `gpu-experts-hi-dense-decode-float` | 126 (8.4e-4)            | 8.8e-4 / 6.4e-5         | 2.4e-4     | 281 (9.1e-3)              | 8.7e-3 / 3.1e-4           | 325/326        |
| `gpu-moe-decode-float`              | 195 (8.7e-4)            | 3.6e-3 / 1.2e-4         | 1.2e-3     | 385 (9.1e-3)              | 1.5e-2 / 6.4e-4           | 324/326        |

ERNIE-4.5-21B-A3B, `Vulkan1` (8802 selections):

| Configuration                       | Forced: differ (widest) | Forced KL, worst / mean | First rows | Unforced: differ (widest) | Unforced KL, worst / mean | Unforced top-1 |
| ----------------------------------- | ----------------------- | ----------------------- | ---------- | ------------------------- | ------------------------- | -------------- |
| CPU production                      | 1003 (1.5e-2)           | 3.3e-2 / 2.1e-3         | 1.1e-2     | 1300 (1.6e-1)             | 1.1e-1 / 4.1e-3           | 315/326        |
| `gpu` (shipped)                     | 425 (3.2e-2)            | 1.3e-2 / 4.3e-4         | 1.7e-3     | 674 (5.2e-2)              | 3.1e-2 / 1.2e-3           | 322/326        |
| `gpu-ub32` (shipped)                | 434 (1.3e-2)            | 1.3e-2 / 4.6e-4         | 1.7e-3     | 680 (2.1e-2)              | 3.1e-2 / 1.3e-3           | 322/326        |
| `gpu-float-ub32` (Float)            | 13 (1.1e-5)             | 3.8e-6 / 1.7e-7         | 1.5e-7     | 57 (3.2e-3)               | 2.7e-3 / 3.7e-5           | 324/326        |
| `gpu-experts-hi`                    | 422 (3.2e-2)            | 6.8e-3 / 4.7e-4         | 2.3e-3     | 664 (1.4e-1)              | 1.8e-2 / 1.3e-3           | 323/326        |
| `gpu-ub32-experts-hi`               | 393 (5.2e-2)            | 5.2e-3 / 4.0e-4         | 2.3e-3     | 659 (5.2e-2)              | 1.8e-2 / 1.3e-3           | 321/326        |
| `gpu-dense-decode-float`            | 397 (3.2e-2)            | 1.3e-2 / 4.1e-4         | 1.7e-3     | 689 (5.2e-2)              | 3.1e-2 / 1.2e-3           | 323/326        |
| `gpu-experts-hi-dense-decode-float` | 405 (3.2e-2)            | 6.8e-3 / 4.5e-4         | 2.3e-3     | 668 (1.4e-1)              | 1.8e-2 / 1.3e-3           | 323/326        |
| `gpu-moe-decode-float`              | 397 (3.2e-2)            | 1.3e-2 / 4.1e-4         | 1.7e-3     | 689 (5.2e-2)              | 3.1e-2 / 1.2e-3           | 323/326        |

Qwen3-30B-A3B, `Vulkan0` (15312 selections):

| Configuration                       | Forced: differ (widest) | Forced KL, worst / mean | First rows | Unforced: differ (widest) | Unforced KL, worst / mean | Unforced top-1 |
| ----------------------------------- | ----------------------- | ----------------------- | ---------- | ------------------------- | ------------------------- | -------------- |
| CPU production                      | 1135 (1.8e-2)           | 5.2e-2 / 2.9e-3         | 1.1e-2     | 1957 (4.7e-2)             | 1.0e-1 / 4.7e-3           | 307/319        |
| `gpu` (shipped)                     | 339 (6.0e-4)            | 2.2e-3 / 1.8e-4         | 3.8e-2     | 974 (1.7e-2)              | 1.4e-2 / 9.1e-4           | 318/319        |
| `gpu-ub32` (shipped)                | 344 (5.8e-3)            | 2.0e-3 / 1.8e-4         | 3.8e-2     | 1135 (4.1e-2)             | 2.1e-2 / 1.1e-3           | 312/319        |
| `gpu-float-ub32` (Float)            | 20 (3.4e-4)             | 5.8e-6 / 4.5e-7         | 1.2e-5     | 304 (2.2e-2)              | 1.7e-2 / 2.3e-4           | 319/319        |
| `gpu-experts-hi`                    | 318 (1.7e-3)            | 1.8e-3 / 1.5e-4         | 2.5e-4     | 1101 (2.2e-2)             | 1.3e-2 / 1.1e-3           | 313/319        |
| `gpu-ub32-experts-hi`               | 326 (6.3e-4)            | 1.6e-3 / 1.6e-4         | 2.5e-4     | 1033 (4.1e-2)             | 4.0e-2 / 1.1e-3           | 314/319        |
| `gpu-dense-decode-float`            | 276 (5.3e-4)            | 1.9e-3 / 1.0e-4         | 3.8e-2     | 960 (3.7e-2)              | 1.4e-2 / 8.6e-4           | 319/319        |
| `gpu-experts-hi-dense-decode-float` | 262 (1.7e-3)            | 1.8e-3 / 7.8e-5         | 2.5e-4     | 1075 (2.2e-2)             | 1.3e-2 / 1.0e-3           | 314/319        |
| `gpu-moe-decode-float`              | 276 (5.3e-4)            | 1.9e-3 / 1.0e-4         | 3.8e-2     | 960 (3.7e-2)              | 1.4e-2 / 8.6e-4           | 319/319        |

Qwen3-30B-A3B, `Vulkan1` (15312 selections):

| Configuration                       | Forced: differ (widest) | Forced KL, worst / mean | First rows | Unforced: differ (widest) | Unforced KL, worst / mean | Unforced top-1 |
| ----------------------------------- | ----------------------- | ----------------------- | ---------- | ------------------------- | ------------------------- | -------------- |
| CPU production                      | 1135 (1.8e-2)           | 5.2e-2 / 2.9e-3         | 1.1e-2     | 1957 (4.7e-2)             | 1.0e-1 / 4.7e-3           | 307/319        |
| `gpu` (shipped)                     | 564 (1.7e-2)            | 3.3e-3 / 4.4e-4         | 3.8e-2     | 1341 (4.1e-2)             | 2.2e-2 / 1.6e-3           | 313/319        |
| `gpu-ub32` (shipped)                | 574 (1.7e-2)            | 3.4e-3 / 4.1e-4         | 3.9e-2     | 1447 (2.2e-2)             | 1.6e-2 / 1.6e-3           | 313/319        |
| `gpu-float-ub32` (Float)            | 14 (2.4e-5)             | 4.0e-6 / 1.5e-7         | 6.7e-8     | 315 (2.2e-2)              | 5.0e-2 / 4.4e-4           | 319/319        |
| `gpu-experts-hi`                    | 528 (1.7e-2)            | 2.5e-3 / 3.7e-4         | 1.3e-3     | 1344 (3.7e-2)             | 3.8e-2 / 1.6e-3           | 312/319        |
| `gpu-ub32-experts-hi`               | 505 (1.7e-2)            | 4.1e-3 / 4.0e-4         | 1.3e-3     | 1375 (4.1e-2)             | 2.7e-2 / 1.6e-3           | 311/319        |
| `gpu-dense-decode-float`            | 518 (5.8e-3)            | 3.3e-3 / 3.5e-4         | 3.8e-2     | 1311 (4.1e-2)             | 2.2e-2 / 1.5e-3           | 315/319        |
| `gpu-experts-hi-dense-decode-float` | 467 (6.4e-3)            | 2.5e-3 / 2.9e-4         | 1.3e-3     | 1280 (2.7e-2)             | 3.8e-2 / 1.4e-3           | 312/319        |
| `gpu-moe-decode-float`              | 518 (5.8e-3)            | 3.3e-3 / 3.5e-4         | 3.8e-2     | 1311 (4.1e-2)             | 2.2e-2 / 1.5e-3           | 315/319        |

What the numbers say:

- **The first-row defect is gone where the routed experts carried it.**
  Qwen3-30B-A3B's first two positions go from 3.8e-2 to 2.5e-4 on the RX 7900
  XTX and from 3.8e-2 and 3.9e-2 to 1.3e-3 on the integrated GPU, both now under
  the CPU production's 1.1e-2; what is left on the integrated GPU is its int8
  dense prefill GEMM (with the routed experts float it measured 1.2e-3). ERNIE's
  go from 1.2e-3 to 2.4e-4 on the RX 7900 XTX and from 1.7e-3 to 2.3e-3 on the
  integrated GPU, where the same dense GEMM sets them.
- **The forced KL drops on the RX 7900 XTX, less evenly on the integrated GPU.**
  RX 7900 XTX: ERNIE's worst from 3.6e-3 to 8.8e-4 and 6.0e-4, mean from 1.4e-4
  and 1.3e-4 to 9.3e-5 and 9.6e-5; Qwen3-30B-A3B's worst from 2.2e-3 and 2.0e-3
  to 1.8e-3 and 1.6e-3, mean 1.8e-4 to 1.5e-4 and 1.6e-4. Integrated GPU:
  ERNIE's worst halves (1.3e-2 to 6.8e-3 and 5.2e-3) while its mean moves from
  4.3e-4 to 4.7e-4 at the shipped chunk height; Qwen3-30B-A3B's worst goes from
  3.3e-3 to 2.5e-3 at the shipped chunk height and from 3.4e-3 to 4.1e-3 at 32
  rows.
- **The routing gap stays.** Forced, 1% to 21% fewer selections differ (242 to
  192 and 247 to 203 on ERNIE, 339 to 318 and 344 to 326 on Qwen3-30B-A3B on the
  RX 7900 XTX; 425 to 422, 434 to 393, 564 to 528 and 574 to 505 on the
  integrated GPU), against 13 to 20 for Float. The widest margin moves both
  ways: on the RX 7900 XTX ERNIE's from 1.7e-3 to 9.3e-4 and 7.5e-4,
  Qwen3-30B-A3B's from 6.0e-4 to 1.7e-3 and from 5.8e-3 to 6.3e-4; on the
  integrated GPU it stays at 3.2e-2 and 1.7e-2, except ERNIE at 32 rows, 1.3e-2
  to 5.2e-2. That is the simulation's finding: the routers read the ordinary
  blocks' int8 rounding, which the outlier quantizer does not touch.
- **Unforced, nothing a user sees moves beyond the near ties.** Top-1 agreement
  ranges 311 to 326 with the parameter on against 312 to 324 shipped; the
  largest change is Qwen3-30B-A3B at the shipped chunk height on the RX 7900
  XTX, 318 to 313. Unforced KL measures where near ties fell (the first
  measurement's finding), and its worst moves both ways.

### (d) The dense decode GEMVs on float

`gpu-dense-decode-float` against `gpu` (the decode rows' dense `Linear`s on the
dequantizing GEMVs, everything else shipped):

- **Forced selections differing drop 7% to 19%**: ERNIE 242 to 195 and 425 to
  397, Qwen3-30B-A3B 339 to 276 and 564 to 518 (RX 7900 XTX, integrated GPU);
  the widest margin narrows on Qwen3-30B-A3B's integrated GPU (1.7e-2 to 5.8e-3)
  and nowhere widens.
- **The mean forced KL drops 5% to 44%** (ERNIE 1.4e-4 to 1.2e-4 and 4.3e-4 to
  4.1e-4, Qwen3-30B-A3B 1.8e-4 to 1.0e-4 and 4.4e-4 to 3.5e-4); the worst stays
  within 15% and the first rows do not move (they are prefill rows).
- **Unforced top-1** is level or one or two better (324, 319, 323, 315 against
  324, 318, 322, 313).
- **With the outlier quantizer on as well**
  (`gpu-experts-hi-dense-decode-float`) the two add up on the RX 7900 XTX: 126
  selections differing on ERNIE (242 shipped) at a mean KL of 6.4e-5 (1.4e-4),
  262 on Qwen3-30B-A3B (339) at 7.8e-5 (1.8e-4); on the integrated GPU 405 (425)
  and 467 (564).

Decode speed with the dense GEMVs float is under Speed below (the same on
Qwen3-30B-A3B, 3.3% slower on ERNIE on the RX 7900 XTX, 18% slower on ERNIE on
the integrated GPU). `mmv_mw.decode_int8 = false` (then
`kernels.vulkan.mmv_mw = false`) takes the int8 decode GEMVs off for every
model; its MoE-only form is the tuning parameter **`mmv_mw.moe_float`**, on by
default on every device since 2026-11-26 ("On by default" below; off:
`--set kernels.vulkan.tune.mmv_mw.moe_float=false` or
`INFR_TUNE=mmv_mw.moe_float=false`). With it on, a graph that runs an
`Op::MoeFfn` lowers every one-row `Linear`, and an MTP verify batch's (which
must score as one row does), exactly as `mmv_mw.decode_int8 = false` does (the
adapter's `moe_decode_float`); a graph without routed experts is untouched. A
part of a forward compiled on its own (a multi-GPU segment, a layer-major
prefill's layer span) answers for the whole forward (`Graph::part_of_routed`),
so a part without an `Op::MoeFfn` follows the model. Its harness configuration
was `gpu-moe-decode-float`, whose rows are in the tables above; on both MoE
models and both GPUs they equal `gpu-dense-decode-float`'s figure for figure.
With the parameter on by default those configurations are the shipped `gpu` run,
and `DIAGNOSIS_CONFIGS` holds the off side instead (below).

Tests: `moe_decode_float_switch` (adapter, both GPUs) builds two one-row decode
graphs with two Q4_K `Linear`s at int8-GEMV size, one fused with its residual
`Add`, one graph also running a `MoeFfn`: by default and with the parameter set
on, the MoE graph builds exactly the kernels of `mmv_mw.decode_int8 = false` and
gets its output bits, the dense graph those of the parameter set off; set off,
both take the int8 GEMV at both decode sites.
`gpu_seam_tolerance_moe_decode_float_reaches_moe_models_only` does the same on
the real models (ERNIE-4.5-21B-A3B against Qwen3-0.6B), on whole forced runs'
logits bits: the shipped run against `gpu-dense-decode-float` and
`gpu-moe-decode-int8` (the parameter off). Red runs (2026-11-25, `Vulkan0`):
with the switch never taking effect, both fail on the MoE side; with it taking
effect on every graph, both fail on the dense side.

### Speed

**Where the first build's cost was.** `INFR_PROF_OPS=1` per-op device time of
one Qwen3-30B-A3B pp512 forward (`infr bench -p 512 -n 0 -r 3`, `Vulkan0`, the
mean over the reps' forwards; load not recorded for these runs), the shipped
configuration against the parameter on:

| ms per forward                | shipped | `experts_hi`, `8004eefe` | `experts_hi`, now |
| ----------------------------- | ------- | ------------------------ | ----------------- |
| all dispatches                | 123.9   | 137.4                    | 125.1             |
| expert gate/up GEMMs          | 53.7    | 62.4                     | 53.9              |
| expert down GEMMs             | 28.5    | 31.8                     | 28.7              |
| gate/up quantizer (`_gather`) | 2.7     | 3.8                      | 3.3               |
| down quantizer                | 1.1     | 1.5                      | 1.3               |

(the shipped column is the `8004eefe` run's; the run beside the new build read
123.7 in all and the same per-kernel figures within 0.2 ms.) Nine tenths of the
first build's cost was in the expert GEMMs, which loaded every row's remainder
after every block (four more global loads per thread per block, and a branch per
row) to use it on 0.001% to 0.1% of blocks; the quantizer's extra reductions and
writes were the rest. The RADV shader statistics agree: the tiles these models
run (`_xp32w`) kept the plain builds' register counts (72 VGPRs for Q4_K, 96 for
Q6_K) and added the loads inside the block loop.

**What changed.** A block that splits is now marked by the sign bit of its f16
scale, which the GEMM loads anyway; a row reads `hres` only when its block is
marked, and a thread with no marked row takes one branch per block. The
quantizer writes `hres` from the outlier's own lane, for split blocks only, and
drops the reduction that carried the remainder to lane 0. Output with the
parameter on is bit-identical to `8004eefe`'s: the logits of a 300-token forced
run (prefill rows and eight decode rows) hash the same on both models, at the
shipped chunk height and at 32 rows, on both GPUs; with the parameter off on
both models on the RX 7900 XTX as well. Every SPIR-V module but the ten `_hi`
builds is byte-identical to `8004eefe`'s (923 compared by SHA-256).

Timed on the RX 7900 XTX (`Vulkan0`), Q4_K_M files, `infr bench -r 3`, shipped
and parameter-on runs alternated with 2 s between processes, no run's log
reporting paged experts (load average 1.2 to 2.5 over the prefill runs, 0.5 to
2.0 over the decode runs, the bench's own threads included):

| pp512, t/s    | shipped                        | `quant_q8.experts_hi` on       | change |
| ------------- | ------------------------------ | ------------------------------ | ------ |
| Qwen3-30B-A3B | 4058.2, 4065.5, 4057.3, 4070.0 | 4023.5, 4015.7, 4006.9, 4019.7 | -1.1%  |
| ERNIE-21B-A3B | 4188.6, 4195.2, 4192.1, 4194.4 | 4131.4, 4140.3, 4123.6, 4133.3 | -1.4%  |

These pp512 figures were measured at `54448f08`, before PR #111 rewrote the Q4_K
`mmq` staging, the `_hi` builds included (`4563cbd7`); they predate that rewrite
and a re-measurement is owed.

The first build measured -8.7% and -8.0% the same way (commit `8004eefe`).

| tg128, t/s    | shipped (int8 dense GEMVs) | `mmv_mw.moe_float` on      | change |
| ------------- | -------------------------- | -------------------------- | ------ |
| Qwen3-30B-A3B | 218.3, 218.2, 218.1, 218.2 | 218.5, 218.9, 218.1, 218.9 | +0.2%  |
| ERNIE-21B-A3B | 218.3, 218.3, 218.1, 218.2 | 211.0, 211.1, 210.9, 210.9 | -3.3%  |

On the integrated GPU (`Vulkan1`, the same method, load average 0.0 to 0.2),
ERNIE-21B-A3B only; Qwen3-30B-A3B was not timed there:

| tg128, t/s    | shipped       | `mmv_mw.moe_float` on | change |
| ------------- | ------------- | --------------------- | ------ |
| ERNIE-21B-A3B | 5.2, 5.3, 5.3 | 4.3, 4.3, 4.3         | -18.4% |

Each figure is one process's mean of three reps (spreads 0.0% to 4.3%). The
`mmv_mw.moe_float` figures match `mmv_mw = false`'s from the first timing (+0.4%
and -3.4%), as they must: on these models the two build the same kernels.

Structurally, with `quant_q8.experts_hi` on:

- **No extra dispatch or pass.** The quantizer and the expert GEMMs are the same
  dispatches; the HI quantizer adds two subgroup reductions per block, and a
  block that splits writes 8 more bytes (its `hres` entry).
- **The expert GEMMs read nothing more for a block that does not split**: the
  mark rides in the scale they load. A marked block costs each of its rows'
  threads one 8-byte load and `TN` shared-memory reads and fused multiply-adds.
- **Two pooled scratch buffers** of `npad × k/32 × 8` bytes (gate/up and down;
  at a 512-token chunk on Qwen3-30B-A3B about 2.1 and 0.8 MB).
- Decode does not change: its routed experts take the float per-row GEMVs.

The A/B, decode and prefill as separate runs (with both parameters now on by
default, the second run of each pair sets its parameter `false`):

```text
INFR_DEV=Vulkan0 infr bench -p 512 -n 0 -r 3 <model.gguf>
INFR_DEV=Vulkan0 infr bench -p 512 -n 0 -r 3 <model.gguf> --set kernels.vulkan.tune.quant_q8.experts_hi=false
INFR_DEV=Vulkan0 infr bench -p 0 -n 128 -r 3 <model.gguf>
INFR_DEV=Vulkan0 infr bench -p 0 -n 128 -r 3 <model.gguf> --set kernels.vulkan.tune.mmv_mw.moe_float=false
```

### On by default

The owner's decision of 2026-11-26 (accuracy first): `quant_q8.experts_hi` and
`mmv_mw.moe_float` are on by default on every device, integrated GPUs included,
so the shipped `gpu` and `gpu-ub32` runs of a routed-expert model now take the
outlier quantizer in their batched expert GEMMs and the dequantizing float GEMVs
for every one-row `Linear`. A dense model reaches neither: the switch is read
only by the `Op::MoeFfn` lowering (`quant_q8.experts_hi`) and by
`moe_decode_float`, which asks `Graph::has_routed_experts` (`mmv_mw.moe_float`).
`mmv_mw.moe_float` stays the default under the accuracy-first rule: it halves
the forced mean KL on `Qwen3-30B-A3B` and the worst unforced KL on
`ERNIE-4.5-21B-A3B`, at a measured +5.1% `tg128@d0` on `Qwen3-30B-A3B Q4_K_M`
(3-round ABBAAB, RX 7900 XTX `Vulkan0`, AMD Windows `2.0.353`: `true` against
`false` 163.4 to 171.8 t/s, commit `ac2dc4a6`; `tg64@d16384` 105.5 to 109.9 t/s,
+4.2%; `pp512@d0` 3217.2 to 3213.8 t/s, -0.1%, flat). Measured 2026-11-26 on
Qwen3-0.6B: the shipped run and `gpu-moe-switches-off` build the same kernel
list on every prompt and score the same per-position KL on both GPUs, and
`gpu_seam_tolerance_moe_decode_float_reaches_moe_models_only` holds the dense
model's shipped logits bit for bit to the parameter-off run's.

`DIAGNOSIS_CONFIGS` now holds the off side: `gpu-no-experts-hi` and
`gpu-ub32-no-experts-hi` (`quant_q8.experts_hi` off), `gpu-moe-decode-int8`
(`mmv_mw.moe_float` off) and `gpu-moe-switches-off` (both off: what shipped
before). `gpu-ub32-moe-float` and `gpu-ub32-dense-float` set the parameter they
would otherwise pick up off, so they split the int8 kernels as they did when the
routing study was measured. The configurations the tables above were measured
with map onto today's as follows (each old one had both parameters off unless it
named one): `gpu-experts-hi` is now `gpu-moe-decode-int8`;
`gpu-moe-decode-float` is now `gpu-no-experts-hi`;
`gpu-experts-hi-dense-decode-float` is now `gpu-dense-decode-float`, which on a
MoE model builds what `gpu` builds; the old `gpu` is now `gpu-moe-switches-off`.
Three have no configuration of their own now: the old `gpu-ub32` (both off at
32-row chunks), `gpu-ub32-experts-hi` (the outlier quantizer at 32-row chunks
with float decode off) and the old `gpu-dense-decode-float` (float decode with
the outlier quantizer off). Each is reproduced by adding the setting that
differs as an environment layer, which a configuration that does not set the
parameter itself leaves in force: `gpu-ub32` under
`INFR_TUNE=quant_q8.experts_hi=false,mmv_mw.moe_float=false`, `gpu-ub32` under
`INFR_TUNE=mmv_mw.moe_float=false`, and `gpu-dense-decode-float` under
`INFR_TUNE=quant_q8.experts_hi=false`. Checked once: `gpu-ub32` under
`INFR_TUNE=mmv_mw.moe_float=false` on ERNIE on the RX 7900 XTX reproduces the
`gpu-ub32-experts-hi` row of the table above (203 selections differing, widest
7.5e-4, prefill worst 6.0e-4).

`measure_gpu_tolerance` on both MoE models and both GPUs (Mesa RADV, native
lanes, tuning rows on), with
`INFR_TOL_ONLY=gpu,gpu-ub32,gpu-no-experts-hi,gpu-ub32-no-experts-hi,gpu-moe-decode-int8,gpu-moe-switches-off`,
forced and (`INFR_TOL_OWN_ROUTING=1`) unforced; no run's log reported paged
experts. "First rows" is the worst KL of the two first positions; a worst is the
worst over the three prompts, a mean the largest of the three prompts' means,
per phase (the tables above give one mean over every phase, so their means are
not comparable with these); "differ" sums the three prompts' expert selections
that differ from the reference's. A forced run takes the reference's tokens and
expert selections, so it measures arithmetic alone. An unforced run
(`INFR_TOL_OWN_ROUTING`) still takes the reference's tokens but its own routers'
selections: once a router near a tie picks other experts, that position's output
and, through the KV cache, every later one carry the difference, so its KL and
top-1 say where near ties fell more than how close the arithmetic is.

Qwen3-30B-A3B, `Vulkan0` (15312 selections):

| Configuration                   | Forced: differ (widest) | First rows | Prefill KL, worst / mean | Decode KL, worst / mean | Unforced: differ | Unforced top-1 |
| ------------------------------- | ----------------------- | ---------- | ------------------------ | ----------------------- | ---------------- | -------------- |
| CPU production                  | 1135 (1.8e-02)          | 7.4e-03    | 5.2e-02 / 3.4e-03        | 1.5e-02 / 4.3e-03       | 1957             | 305/317        |
| `gpu` (shipped, both on)        | 262 (1.7e-03)           | 2.5e-04    | 1.8e-03 / 1.4e-04        | 1.0e-04 / 1.5e-05       | 1075             | 314/319        |
| `gpu-ub32` (shipped)            | 252 (1.0e-03)           | 2.5e-04    | 1.6e-03 / 1.4e-04        | 1.0e-04 / 1.5e-05       | 991              | 315/319        |
| `gpu-no-experts-hi`             | 276 (5.3e-04)           | 3.8e-02    | 1.9e-03 / 2.0e-04        | 6.1e-05 / 1.3e-05       | 960              | 319/319        |
| `gpu-ub32-no-experts-hi`        | 287 (5.8e-03)           | 3.8e-02    | 2.0e-03 / 2.0e-04        | 1.4e-04 / 2.2e-05       | 1142             | 313/319        |
| `gpu-moe-decode-int8`           | 318 (1.7e-03)           | 2.5e-04    | 1.8e-03 / 1.4e-04        | 1.3e-03 / 4.0e-04       | 1101             | 313/319        |
| `gpu-moe-switches-off` (before) | 339 (6.0e-04)           | 3.8e-02    | 1.9e-03 / 2.0e-04        | 2.2e-03 / 4.0e-04       | 974              | 318/319        |

Qwen3-30B-A3B, `Vulkan1` (15312 selections):

| Configuration                   | Forced: differ (widest) | First rows | Prefill KL, worst / mean | Decode KL, worst / mean | Unforced: differ | Unforced top-1 |
| ------------------------------- | ----------------------- | ---------- | ------------------------ | ----------------------- | ---------------- | -------------- |
| CPU production                  | 1135 (1.8e-02)          | 7.4e-03    | 5.2e-02 / 3.4e-03        | 1.5e-02 / 4.3e-03       | 1957             | 305/317        |
| `gpu` (shipped, both on)        | 467 (6.4e-03)           | 1.3e-03    | 2.5e-03 / 4.4e-04        | 4.3e-04 / 8.2e-05       | 1280             | 312/319        |
| `gpu-ub32` (shipped)            | 448 (1.9e-03)           | 1.3e-03    | 4.1e-03 / 4.4e-04        | 3.5e-04 / 7.5e-05       | 1319             | 312/319        |
| `gpu-no-experts-hi`             | 518 (5.8e-03)           | 3.8e-02    | 3.3e-03 / 6.4e-04        | 2.9e-04 / 6.7e-05       | 1311             | 315/319        |
| `gpu-ub32-no-experts-hi`        | 538 (5.8e-03)           | 3.9e-02    | 3.4e-03 / 6.4e-04        | 3.1e-04 / 9.9e-05       | 1430             | 314/319        |
| `gpu-moe-decode-int8`           | 528 (1.7e-02)           | 1.3e-03    | 2.5e-03 / 4.4e-04        | 2.4e-03 / 5.4e-04       | 1344             | 312/319        |
| `gpu-moe-switches-off` (before) | 564 (1.7e-02)           | 3.8e-02    | 3.3e-03 / 6.4e-04        | 1.9e-03 / 4.8e-04       | 1341             | 313/319        |

ERNIE-4.5-21B-A3B, `Vulkan0` (8802 selections):

| Configuration                   | Forced: differ (widest) | First rows | Prefill KL, worst / mean | Decode KL, worst / mean | Unforced: differ | Unforced top-1 |
| ------------------------------- | ----------------------- | ---------- | ------------------------ | ----------------------- | ---------------- | -------------- |
| CPU production                  | 1003 (1.5e-02)          | 1.1e-02    | 3.3e-02 / 2.9e-03        | 1.3e-02 / 2.6e-03       | 1300             | 313/324        |
| `gpu` (shipped, both on)        | 126 (8.4e-04)           | 2.4e-04    | 8.8e-04 / 9.0e-05        | 1.1e-04 / 1.7e-05       | 281              | 325/326        |
| `gpu-ub32` (shipped)            | 146 (6.6e-04)           | 2.4e-04    | 6.0e-04 / 9.7e-05        | 1.1e-04 / 1.6e-05       | 253              | 326/326        |
| `gpu-no-experts-hi`             | 195 (8.7e-04)           | 1.2e-03    | 3.6e-03 / 2.4e-04        | 5.8e-04 / 8.7e-05       | 385              | 324/326        |
| `gpu-ub32-no-experts-hi`        | 195 (7.2e-04)           | 1.1e-03    | 3.6e-03 / 2.4e-04        | 5.9e-04 / 8.8e-05       | 391              | 323/326        |
| `gpu-moe-decode-int8`           | 192 (9.3e-04)           | 2.4e-04    | 8.8e-04 / 9.0e-05        | 4.4e-04 / 1.6e-04       | 353              | 325/326        |
| `gpu-moe-switches-off` (before) | 242 (1.7e-03)           | 1.2e-03    | 3.6e-03 / 2.4e-04        | 1.0e-03 / 1.9e-04       | 417              | 324/326        |

ERNIE-4.5-21B-A3B, `Vulkan1` (8802 selections):

| Configuration                   | Forced: differ (widest) | First rows | Prefill KL, worst / mean | Decode KL, worst / mean | Unforced: differ | Unforced top-1 |
| ------------------------------- | ----------------------- | ---------- | ------------------------ | ----------------------- | ---------------- | -------------- |
| CPU production                  | 1003 (1.5e-02)          | 1.1e-02    | 3.3e-02 / 2.9e-03        | 1.3e-02 / 2.6e-03       | 1300             | 313/324        |
| `gpu` (shipped, both on)        | 405 (3.2e-02)           | 2.3e-03    | 6.8e-03 / 6.2e-04        | 1.6e-03 / 2.5e-04       | 668              | 323/326        |
| `gpu-ub32` (shipped)            | 386 (5.2e-02)           | 2.3e-03    | 5.2e-03 / 4.9e-04        | 1.6e-03 / 2.3e-04       | 641              | 321/326        |
| `gpu-no-experts-hi`             | 397 (3.2e-02)           | 1.7e-03    | 1.3e-02 / 9.5e-04        | 1.3e-03 / 2.7e-04       | 689              | 323/326        |
| `gpu-ub32-no-experts-hi`        | 412 (1.3e-02)           | 1.7e-03    | 1.3e-02 / 9.2e-04        | 1.2e-03 / 2.7e-04       | 696              | 322/326        |
| `gpu-moe-decode-int8`           | 422 (3.2e-02)           | 2.3e-03    | 6.8e-03 / 6.2e-04        | 1.6e-03 / 3.2e-04       | 664              | 323/326        |
| `gpu-moe-switches-off` (before) | 425 (3.2e-02)           | 1.7e-03    | 1.3e-02 / 9.5e-04        | 1.7e-03 / 3.3e-04       | 674              | 322/326        |

What the numbers say:

- **`gpu-moe-switches-off` reproduces the shipped rows of the tables above**
  (the forced selections differing, 339, 564, 242 and 425, and the first rows),
  so the before and after here are the same measurement as there.
- **Where the defaults are closer.** Qwen3-30B-A3B's first rows go from 3.8e-2
  to 2.5e-4 and 1.3e-3; the forced decode rows' worst KL goes from 2.2e-3 to
  1.0e-4 (Qwen3-30B-A3B) and 1.0e-3 to 1.1e-4 (ERNIE) on the RX 7900 XTX, and
  from 1.9e-3 to 4.3e-4 and 1.7e-3 to 1.6e-3 on the integrated GPU; forced
  selections differing drop by 23% to 48% on the RX 7900 XTX and 5% to 17% on
  the integrated GPU.
- **Every figure where the defaults measure worse** (`gpu` against
  `gpu-moe-switches-off`, worst and mean as defined above):
  - forced, ERNIE on the integrated GPU: the first two positions, worst 1.7e-3
    to 2.3e-3 and mean 1.3e-3 to 1.4e-3, as the outlier quantizer's own
    measurement found (the int8 dense prefill GEMM sets them there);
  - forced, Qwen3-30B-A3B on the RX 7900 XTX: the widest margin of a differing
    selection 6.0e-4 to 1.7e-3, and top-1 agreement 319 to 318;
  - forced, ERNIE on the RX 7900 XTX: top-1 agreement 323 to 321;
  - unforced, Qwen3-30B-A3B on the RX 7900 XTX: selections differing 974 to
    1075, top-1 318 to 314, decode KL worst 4.75e-3 to 1.06e-2 and mean 1.36e-3
    to 1.41e-3, prefill mean 1.0e-3 to 1.2e-3, widest margin 1.7e-2 to 2.2e-2;
  - unforced, Qwen3-30B-A3B on the integrated GPU: prefill worst 2.25e-2 to
    3.83e-2 and mean 2.4e-3 to 2.6e-3, top-1 313 to 312;
  - unforced, ERNIE on the RX 7900 XTX: prefill mean 9.7e-4 to 1.0e-3, widest
    margin 6.5e-3 to 9.1e-3;
  - unforced, ERNIE on the integrated GPU: the first two positions, worst 4.8e-3
    to 6.4e-3 and mean 3.3e-3 to 3.6e-3, decode mean 1.4e-3 to 1.5e-3, widest
    margin 5.2e-2 to 1.4e-1.

  Every other figure in the tables is level or closer. The unforced ones move
  both ways across models and GPUs (unforced top-1 is better with the defaults
  on ERNIE on both GPUs, 324 to 325 and 322 to 323), as near ties falling
  differently would.

  How much of that is the metric and how much the change was then measured: the
  same parameter settings at the shipped prefill chunk height and at 32-row
  chunks, unforced, differ by up to 182 selections, 6 top-1 matches and half a
  decade of decode worst KL (Qwen3-30B-A3B, RX 7900 XTX), although one
  configuration run twice gives byte-identical lines. Against that spread the
  unforced losses on Qwen3-30B-A3B on the RX 7900 XTX and on ERNIE on the
  integrated GPU are inside it, and reverse at the other chunk height. Outside
  it are Qwen3-30B-A3B's prefill on the integrated GPU and ERNIE's prefill mean
  on the RX 7900 XTX (both from `quant_q8.experts_hi`) and ERNIE's widest margin
  on the RX 7900 XTX (from `mmv_mw.moe_float`); some of those spreads are zero
  only because a prompt shorter than 32 tokens is one chunk at either height.
  The all-float runs, which differ at 49 to 377 selections, show an unforced
  prefill worst KL of 5.0e-2 on Qwen3-30B-A3B on the integrated GPU, above both
  int8 configurations: that figure follows where a near tie fell, not how close
  the arithmetic is.

These are model measurements, not table rows: the real MoE models still have no
row (see
[`tolerance-gate-blind-spots`](../backlog/tolerance-gate-blind-spots.md)), so no
bound moved.

### Not covered

The paged expert path (`_xpg` builds) and every expert format but Q4_K and Q6_K
keep the shipped quantizer. Metal has no int8 activation path (its experts read
float activations), so it needs nothing; the CPU already splits outliers
(`quantize_q8`, 256-element blocks, "CPU int8 activations"). Windows has run
none of it.

## gemma-3 on the non-coopmat dp4a tier

Measured 2026-11-27 on the Windows machine
([`tolerance-gate-blind-spots`](../backlog/tolerance-gate-blind-spots.md),
[`gemma3-dp4a-int8-left`](../backlog/gemma3-dp4a-int8-left.md)): why gemma-3-1b
Q4_K_M's int8 runs sit far from the CPU reference on a device without
cooperative matrices that has a packed int8 dot, while its float runs pass. Two
devices ran that tier: the Ryzen integrated GPU (`Vulkan1`, RDNA2, AMD
proprietary driver 2.0.353, `driverInfo` "25.10.42 (AMD proprietary shader
compiler)"), which takes it by default, and the RX 7900 XTX (`Vulkan0`, driver
2.0.353, "25.10.36 (LLPC)") with `INFR_NO_COOPMAT=1`. Intel (Mesa ANV), RADV and
GCN did not run here.

### Which switch carries it

Each row is `infr tune check` on the gemma file with `--set` the switch, the
debug log's per-prompt values of the `gpu` (Int8) configuration, the gate's
33-token chat prompt (prompt 1): mean and worst KL. The switches' config paths
are `kernels.vulkan.<name>`; `kq_fma` is the tuning parameter
`kernels.vulkan.tune.gemv.kq_fma`; `dp4a_kq` was `kernels.vulkan.dp4a_kq` then,
now the tuning parameter `gemm.dp4a_kq`, and `mmv_mw` was
`kernels.vulkan.mmv_mw`, now `mmv_mw.decode_int8` for every format. Reference
cache on.

| Switches                            | integrated, prefill | integrated, decode | 7900 XTX no coopmat, prefill | 7900 XTX no coopmat, decode |
| ----------------------------------- | ------------------- | ------------------ | ---------------------------- | --------------------------- |
| defaults                            | 1.09e-2 / 5.10e-2   | 9.18e-3 / 5.33e-2  | 1.35e-2 / 8.09e-2            | 8.27e-3 / 5.57e-2           |
| `i8_dot=false`                      | 7.71e-5 / 1.62e-3   | 5.76e-5 / 1.04e-3  | 1.45e-5 / 3.01e-4            | 8.37e-6 / 1.35e-4           |
| `dp4a_kq=false`                     | 1.09e-2 / 5.10e-2   | 9.18e-3 / 5.33e-2  | 1.35e-2 / 8.09e-2            | 8.27e-3 / 5.57e-2           |
| `mmv=false`                         | 1.09e-2 / 5.10e-2   | 9.18e-3 / 5.33e-2  | 1.35e-2 / 8.09e-2            | 8.27e-3 / 5.57e-2           |
| `dp4a_kq=false`, `mmv=false`        | 1.09e-2 / 5.10e-2   | 9.18e-3 / 5.33e-2  | 1.35e-2 / 8.09e-2            | 8.27e-3 / 5.57e-2           |
| `mmv_mw=false`                      | 1.09e-2 / 5.10e-2   | 7.20e-3 / 4.16e-2  | 1.35e-2 / 8.09e-2            | 8.62e-3 / 4.62e-2           |
| `mrow=false`                        | 1.09e-2 / 5.10e-2   | 9.18e-3 / 5.33e-2  | 1.35e-2 / 8.09e-2            | 8.27e-3 / 5.57e-2           |
| `mmq=false`                         | 1.09e-2 / 5.10e-2   | 9.18e-3 / 5.33e-2  | not run                      | not run                     |
| `mmv_mw`, `mmv`, `mrow` all `false` | 1.09e-2 / 5.10e-2   | 7.20e-3 / 4.16e-2  | 1.35e-2 / 8.09e-2            | 8.62e-3 / 4.62e-2           |
| `mmq_fallback=false`                | 7.71e-5 / 1.62e-3   | 1.45e-3 / 6.97e-3  | 1.45e-5 / 3.01e-4            | 1.64e-3 / 1.22e-2           |
| `kq_fma=true`                       | 1.09e-2 / 5.10e-2   | 7.64e-3 / 6.33e-2  | 1.35e-2 / 8.09e-2            | 8.36e-3 / 4.60e-2           |

On the 180-token prompt (prompt 2) the same runs give a prefill mean of 9.64e-3
(integrated) and 5.79e-3 (7900 XTX) at the defaults; with `dp4a_kq=false`
5.85e-3 and 1.48e-2: one device better, the other worse.

What it says:

- **The prefill GEMM carries it.** In the non-coopmat tier `nc_gemm_choice`
  picks the int8 `mmq` tile on `caps.i8_dot` and reads neither the removed
  `kernels.vulkan.mmq` key (which named the coopmat tier's `mmq` arm) nor `mmv`;
  only `gemm.mmq_fallback=false`, which takes the whole tier away (the prefill
  then runs the float per-row GEMVs), `i8_dot=false`, or `gemm.mmq=false` (which
  removes `NcGemm::Mmq` from that tier; not in this table) moves it. With the
  prefill on float the prefill rows come to the float runs' level on both
  devices.
- **The decode rows inherit it.** They attend to the KV the int8 prefill wrote:
  with every int8 decode GEMV off they barely move (9.18e-3 to 7.20e-3), and
  with only the prefill on float, the int8 decode GEMVs alone leave 1.45e-3 and
  1.64e-3. The short prompt never reaches the dp4a K-quant GEMM.
- **No kernel is wrong.** The kernels' decompositions hold
  (`dp4a_kq_matches_its_decomposition` and the test below, at 1e-7 of the term
  sum, when this was measured; the dp4a GEMM's Q4_K and Q6_K builds are now held
  to their own bound by `kernel_precision`'s `int8_dp4a` cases,
  [tolerance-by-data-type](../plan/tolerance-by-data-type.md) S5e), and the
  distance is the size the 32-element int8 rounding itself gives: the CPU
  reference with every quantized `Op::Linear` dotting its activation after a
  round trip through `quant_q8`'s scheme (`cpu_act_quant`'s
  `per_position_against_the_reference`,
  `INFR_AQ_SCHEMES=32:0:0:127 INFR_AQ_SIM32=32:0:0:127`, its own four prompts)
  measures a mean KL from position 2 on of 3.1e-2, 6.9e-3, 5.4e-3 and 1.2e-2.

### Why a cooperative-matrix device measures less

gemma-3-1b Q4_K_M keeps most of its projections in 32-element formats: every
layer's `attn_q`, `attn_k`, `ffn_gate` and `ffn_up` are Q5_0, `attn_v` is Q5_0
or Q8_0, and only `attn_output` (Q4_K) and `ffn_down` (Q4_K or Q6_K) are
K-quants (the GGUF's tensor table). The two tiers quantize different Linears.
The kernel lists of the `gpu` run on the 7900 XTX (`measure_gpu_tolerance`,
`INFR_TOL_ROWS=1`, prompt 1):

- with cooperative matrices: `native_gemm_i8cm_q4k_m` and
  `native_gemm_i8cm_q6k_m` (int8 activations from `quant_q8`) for the K-quants,
  and `native_gemm_warp_q5_0_n128`, `native_gemm_warp_q8_0_n128_ag` and
  `native_gemm_warp_q8_0_sk_ag` (f16 activations) for the rest;
- without them: `native_gemm_mmq_q4k_streamed`, `native_gemm_mmq_q6k_streamed`,
  `native_gemm_mmq_q5_0` and `native_gemm_mmq_q8_0`, every one on int8
  activations.

So the non-coopmat tier adds int8 activations on five of a layer's seven
projections. In the simulation that share is the larger one: the K-quants'
inputs alone on int8 give 1.3e-2, 3.4e-3, 2.0e-3 and 1.3e-3; the Q5_0 and Q8_0
inputs alone 2.0e-2, 4.0e-3, 4.1e-3 and 3.6e-3 (the CPU dispatch splits the
weights the same way, `linear_tap::uses_q8_32`). On the device the 33-token
prompt's prefill mean is 1.63e-3 with cooperative matrices (worst 1.16e-2) and
1.35e-2 without them; that is the gap between the two tiers.

### What changes the int8 rounding would buy

The same simulation, both activation paths on the scheme named, mean KL from
position 2 on for the four prompts:

| Scheme (`block:keep:ratio:qmax`)                         | prompt 0 | prompt 1 | prompt 2 | prompt 3 |
| -------------------------------------------------------- | -------- | -------- | -------- | -------- |
| 32-element blocks, int8 (the GPU's)                      | 3.1e-2   | 6.9e-3   | 5.4e-3   | 1.2e-2   |
| the same, largest kept exact past 16x the next           | 1.8e-2   | 8.8e-3   | 6.7e-3   | 2.1e-3   |
| the same, two kept past 16x                              | 3.2e-2   | 5.3e-3   | 4.8e-3   | 3.2e-3   |
| the same, largest kept past 8x                           | 2.5e-2   | 5.3e-3   | 5.9e-3   | 1.9e-3   |
| the same, largest kept past 4x                           | 1.4e-2   | 4.2e-3   | 3.7e-3   | 2.5e-3   |
| 16-element blocks                                        | 2.2e-2   | 5.7e-3   | 4.4e-3   | 2.7e-3   |
| 8-element blocks                                         | 7.3e-3   | 2.6e-3   | 1.7e-3   | 1.5e-3   |
| 32-element blocks, int16                                 | 4e-6     | 1e-6     | 1e-6     | 1e-6     |
| 32-element blocks, scale chosen for least error          | 2.1e-2   | 8.8e-3   | 8.6e-3   | 8.7e-3   |
| two int8 codes, the second on the remainder's own scale  | 2e-6     | 1e-6     | 0        | 1e-6     |
| two int8 codes, the second at a fixed 1/254 of the first | 4e-6     | 1e-6     | 1e-6     | 1e-6     |
| two codes on the Q5_0/Q8_0 inputs, one on the K-quants'  | 1.0e-2   | 4.0e-3   | 3.6e-3   | 7.4e-4   |

("Scale chosen for least error" searches 0.60 to 1.00 times `amax / 127` in
steps of 0.01 per block for the smallest squared error; the two-code rows put a
second int8 code on what the first leaves, the first on `amax / 127` as now. The
last row keeps the K-quants' inputs on one code: what is left is about the
K-quants' share found above.)

An outlier split like the CPU's, which fixed the routed experts' first rows
("The routed experts' outlier quantizer"), does not fix gemma-3: its distance is
the ordinary rounding of every block, amplified by the model (the CPU's
[`gemma3-cpu-int8-noise`](../backlog/gemma3-cpu-int8-noise.md) found the same of
its own 256-element int8 activations). Neither does a better scale. Only more
precision per element closes it: 8-element blocks take it down three to eight
times, a second int8 code on the remainder to the float level, and it is needed
on the inputs of every format.

### How unsteady these figures are

The int8 figures move a lot between computations that are no less accurate than
each other: the same kernel set gives 1.09e-2 on one device and 1.35e-2 on the
other, and `dp4a_kq=false` lowers the 180-token prompt's prefill mean on one
device and raises it on the other (above). The Intel figures
([The Intel Xe1 bring-up gate runs and the RoPE fix on the AMD GPUs (2026-11-27 to 2026-12-17)](../testing/gpu-tolerance/shadow-sweeps.md#the-intel-xe1-bring-up-gate-runs-and-the-rope-fix-on-the-amd-gpus-2026-11-27-to-2026-12-17):
prefill mean 6.20e-2, decode 5.94e-2 on the same prompt) are larger than both
AMD devices' by a factor of four to six. On the Intel iGPU that is the same
rounding landing differently: the `dp4a_kq` tile is as accurate there as the
`mmq` tile, the two differ in the model by at most 3.7e-5 of the row RMS, and
that alone moves the 180-token prompt's prefill mean from 6.17e-3 to 5.69e-2
([`gemma3-dp4a-int8-left`](../backlog/gemma3-dp4a-int8-left.md) has the runs).

Recorded 2026-11-29, while investigating gemma-3's one-code prefill on the
Raptor Lake-U iGPU:

- **One code on gemma-3 has no Intel kernel defect behind it; it is that
  fragile** (investigated 2026-11-29 on the Raptor Lake-U iGPU, Mesa ANV, `main`
  at `d0c9ab18`, `INFR_TUNE=gemm.mmq_lo=false`, reference cache on). The gate
  fails it on two prompts:
  - **Prompt 2 (180 tokens):** prefill mean 5.69e-2, worst 0.59 at position 155.
    With `--set kernels.vulkan.dp4a_kq=false` (now
    `INFR_TUNE=gemm.dp4a_kq=false`) it is 6.17e-3, which matches the CPU
    simulation of exact one-code quantization on that prompt (`cpu_act_quant`'s
    `per_position_against_the_reference`, scheme `32:0:0:127`, on the gate's
    prompts: a mean of 6.1e-3 from position 2 on, the decoded positions
    included). Every other check found the tile correct:
    - `dp4a_kq_matches_its_decomposition`, run at `ffn_down`'s shape (K 6912, N
      1152, M 180): worst 4.1e-8 to 5.2e-8 of the term sum.
    - On gemma-3's real `ffn_down` weights (layers 0, 3, 8, 12, 20 and 25), fed
      the CPU run's real prompt-2 activations, at M 180 (and 128 for layers 0, 8
      and 20), it is as accurate against the decomposition as the `mmq` tile:
      7.7e-6 to 2.7e-5 of the row RMS for both. `attn_output` was checked on
      real weights with synthetic activations only.
    - `debug.full_barrier=true` leaves every value bit-identical.
    - In the model, the `mmq` tile overwriting its output restores 6.17e-3 bit
      for bit, so it writes nothing outside its output.
    - In the model, on the same inputs, the two tiles' outputs differ by at most
      3.7e-5 of the row RMS (median 3.6e-6, 156 dispatches), with no non-finite
      scale or sum.

    So a last-bit change in one GEMM moves the prompt's KL ninefold. On AMD (the
    Windows session, the same build) the same switch moves prompt 2 the other
    way: the Ryzen iGPU from 9.06e-3 to 1.62e-2, the 7900 XTX without coopmat
    from 5.3e-3 to 7.5e-3. Changing the chunk height does not test this: each
    tile sums a row in an order that does not depend on the chunk, and prompt 2
    stayed at 5.65e-2 at 96, 160 and 180 rows.

  - **Prompt 1 (33 tokens):** 3.36e-2 with either tile. It never reaches
    `dp4a_kq` (`DP4A_KQ_MIN_ROWS`). The 7900 XTX without coopmat fails the same
    prompt at 5.97e-2, the Ryzen iGPU passes it at 6.0e-3, and both run the same
    kernels. Intel, the XTX and the CPU simulation all peak at position 13
    (0.22, 0.36, 1.37).

  What it means: whether gemma-3 passes on one code depends on last-bit
  rounding, not on a kernel being wrong. No kernel fix makes it pass reliably.
  What would: a better one-code scheme, such as the `-DHI` outlier split applied
  to the dense prefill (not measured), or two codes (`gemm.mmq_lo`, shipped for
  this class). Intel being four to six times AMD's figures is this scatter, not
  a defect.

  llama.cpp (`ref/llama.cpp` at `9fa7a33cb`) runs the same scheme on this iGPU:
  its Vulkan backend reports `int dot: 1 | matrix cores: none` and quantizes
  every quantized matmul's activations to `Q8_1`, one int8 code per element in
  32-element blocks. Its `llama-perplexity --kl-divergence` on gemma-3-1b
  Q4_K_M, against its own float run (`GGML_VK_DISABLE_INTEGER_DOT_PRODUCT=1`),
  16 chunks of 512 tokens of this repo's README and
  `docs/testing/gpu-tolerance.md`: mean KLD 5.15e-3, 99th percentile 4.40e-2,
  maximum 1.27; with `-ub 32`, 4.82e-3 and maximum 0.61; its CPU backend 4.70e-3
  and maximum 0.38. It has no gate, and a maximum of 1.27 is past the gate's
  0.52 per-position bound for this model.

One measurement is not understood. A scratch build that raised every
f16-subnormal block scale to f16's least normal value (below) moved the 33-token
prompt's prefill mean from 1.09e-2 to 2.41e-2 on the integrated GPU and from
1.35e-2 to 7.02e-2 on the 7900 XTX, although a second scratch build, which wrote
a NaN scale for exactly those blocks, left that prompt's prefill rows as they
were and turned position 40 (a decode row) NaN first: by that, no prefill block
of the prompt has such a scale. Compared on a synthetic 64 x 6912 input on the
integrated GPU, the first build's codes, scales and sums were bitwise the same
as the shipped quantizer's, plain and outlier builds. What else that build
changed on gemma-3's activations was not found.

### How far one ulp moves the 33-token prompt

Measured 2026-12-27 on the Ryzen 5 7600's integrated GPU (`Vulkan1`, RADV, Mesa
26.3.1), gemma-3-1b `Q4_K_M`, the `gpu` configuration, prompt 1, to tell a
kernel's effect on this prompt from its scatter, and to weigh `gemm.mmq_lo` for
this card.

**Method.** 24 copies of the file, each with every one of the 1152 f32 of
`blk.0.attn_norm.weight` moved by -1, 0 or +1 ulp at random
(`numpy.random.default_rng(seed).integers(-1, 2, 1152)` added to the bit
patterns, seeds 2 to 25). Each copy is scored against its own f32 CPU reference
(`measure_gpu_tolerance`, `INFR_TOL_REFCACHE=off`), so a KL is the run's own
error, not the perturbation's effect. "Outside" means past the Int8 row: mean KL
over 2.7e-2 or worst KL over 0.52.

**What to choose from.** Two codes can be switched on per weight format and per
card (`gemm.mmq_lo@<format>` in a tuning row), not per model: a row for this
card slows every model that has the format. gemma-3's int8 Linears are Q5_0,
Q8_0, Q6_K and Q4_K; Qwen3's are Q4_K and Q6_K. pp512 in t/s, both runs of each
arm:

| Two codes on     | Outside, of 24 | Outside in prefill, decode | Worst mean KL, prefill, decode | Worst KL, prefill, decode | gemma-3-1b pp512      | Qwen3-1.7B pp512      | Qwen3-8B pp512      |
| ---------------- | -------------- | -------------------------- | ------------------------------ | ------------------------- | --------------------- | --------------------- | ------------------- |
| none (default)   | 10             | 10, 10                     | 1.13e-1, 8.0e-2                | 1.19, 0.48                | 478.45, 478.57        | 227.96, 230.56        | 47.83, 47.76        |
| Q5_0, Q8_0       | 22             | 9, 22                      | 7.6e-2, 2.02e-1                | 0.67, 1.47                | 354.13, 354.04 (−26%) | 230.23, 230.72        | 47.76, 47.78        |
| Q5_0, Q8_0, Q6_K | 16             | 1, 16                      | 5.5e-2, 1.55e-1                | 0.51, 0.71                | 324.09, 323.73 (−32%) | 206.37, 206.27 (−10%) | 42.67, 42.52 (−11%) |
| every format     | 0              | 0, 0                       | 1.4e-4, 2.5e-2                 | 2.9e-3, 0.24              | 299.98, 299.66 (−37%) | 139.74, 139.42 (−39%) | 27.07, 27.07 (−43%) |

- **Only every format at once holds the row**, and it costs over a third of the
  prefill speed on every model here. The two partial arms cost speed and leave
  the row more often than the default does, through their decode.
- **Decode speed does not change with the parameter:** gemma-3-1b tg128 is 28.86
  and 28.92 t/s with one code, 28.88 and 28.88 with two on every format. The
  decode GEMVs (`native_mmv_mrow_*`) keep one code in every arm. tg128
  (`-p 0 -n 128 -r 5`) was not run on the partial arms.
- **Commands:** `infr bench <model> -p 512 -n 0 -r 3` (`-r 1` for Qwen3-8B), the
  arms in the order of the table and then in reverse, under `gatr perf`, started
  at a 1-minute load under 1, at `54af6ceae`.
- **Decision (owner, 2026-12-27): the cards keep one code, and these cells are
  documented as unstable.** gemma-3-1b `Q4_K_M` in the `gpu` configurations can
  leave the Int8 row by chance: prompts 1 and 2 on the Raphael, prompt 1's
  decode on the RX 7900 XTX. The row is not widened, no tuning row is added, and
  the cells get no known-defect entry, so a gate run can be red there. Such a
  red is compared with the scatter below before it is taken for a regression.

**The scatter itself.** The runs were made because the prefill on the unchanged
file went from mean 2.67e-2, worst 0.217 to 7.37e-2, 0.617 at `54af6ceae`, which
makes the norm scale's mean `precise` and so moves outputs in their last bits.

| Run                            | Phase   | Mean KL: min, median, max | Over 2.7e-2 | Worst KL: min, median, max | Over 0.52 |
| ------------------------------ | ------- | ------------------------- | ----------- | -------------------------- | --------- |
| one code, before (`499496c66`) | prefill | 6.2e-3, 1.70e-2, 1.11e-1  | 8 of 24     | 2.3e-2, 0.18, 1.18         | 4         |
| one code, `54af6ceae`          | prefill | 4.8e-3, 1.67e-2, 1.13e-1  | 10 of 24    | 1.6e-2, 0.22, 1.19         | 3         |
| one code, before               | decode  | 4.0e-3, 1.52e-2, 7.5e-2   | 9 of 24     | 1.7e-2, 0.11, 0.56         | 1         |
| one code, `54af6ceae`          | decode  | 4.4e-3, 1.24e-2, 8.0e-2   | 10 of 24    | 2.8e-2, 0.11, 0.48         | 0         |
| emulated one code on the CPU   | prefill | 4.9e-3, 1.29e-2, 8.6e-2   | 7 of 24     | 1.6e-2, 0.21, 0.73         | 3         |
| emulated one code on the CPU   | decode  | 3.1e-3, 1.19e-2, 9.0e-2   | 7 of 24     | 9.8e-3, 0.10, 0.515        | 0         |
| the CPU's own int8 path        | prefill | 1.18e-2, 1.25e-1, 1.43e-1 | 23 of 24    | 4.5e-2, 1.27, 1.55         | 23        |
| the CPU's own int8 path        | decode  | 6.4e-3, 5.6e-2, 7.5e-2    | 23 of 24    | 4.5e-2, 0.33, 0.51         | 0         |

- **It is sensitivity, not an effect of that commit.** Paired by seed, prefill p
  = 0.60 and decode p = 0.81 (Wilcoxon signed rank on the log of the mean KL,
  two-sided; the test and its limits were fixed before the runs). On either
  build 8 to 10 of 24 files that differ by an ulp in one norm leave the row; the
  unchanged file is one draw, and any change to a last bit draws again.
- **Read the counts, not the medians.** The values fall into two groups, near
  1e-2 and near 7e-2, and the row's bound lies between them, so a median can
  jump from one group to the other.
- **With one code, nothing here points at a kernel.** The emulated reference
  computes one code exactly as the format defines it, and scatters over the same
  range. On the same 24 files the card leaves the row on 10 in either phase, the
  emulation on 7 (paired p = 0.51 in both).
- **What this does not show:** pairs this few find a large shift, not a small
  one, and this is one prompt of one model on one driver.
- **A single run of this prompt says nothing about a kernel** unless the change
  is far larger than this spread, as two codes on every format are.
- **What is left with two codes on every format** is the decode GEMVs' own
  rounding: with `mmv_mw.decode_int8=false` as well, the unchanged file's decode
  mean is 2.3e-5. Its worst seed is 8% inside the row.
- **With two codes on Q5_0 and Q8_0 only, the card's prefill is further out than
  its own emulation**, which computes two codes as well (same 24 files, the
  table below): the card's mean KL is the higher one on 21 files, by 3.3 times
  in the geometric mean. That is more than the scatter. The cause is not known:
  a kernel, or something the emulation leaves out. No shipped setting runs this
  mix.
- **That arm's decode is far out in the emulation too** (19 of 24), so most of
  it comes from the mix of codes itself and not from a kernel.

| Q5_0, Q8_0 on two codes | Phase   | Mean KL: min, median, max | Over 2.7e-2 | Worst KL: min, median, max | Over 0.52 | Paired p |
| ----------------------- | ------- | ------------------------- | ----------- | -------------------------- | --------- | -------- |
| the card                | prefill | 3.1e-3, 2.00e-2, 7.6e-2   | 9 of 24     | 2.2e-2, 0.21, 0.67         | 4         | 0.0004   |
| emulated on the CPU     | prefill | 1.5e-3, 4.0e-3, 3.0e-2    | 1 of 24     | 5.4e-3, 0.046, 0.28        | 0         |          |
| the card                | decode  | 6.1e-3, 1.04e-1, 2.02e-1  | 22 of 24    | 3.5e-2, 0.57, 1.47         | 14        | 0.074    |
| emulated on the CPU     | decode  | 2.3e-3, 5.5e-2, 2.05e-1   | 19 of 24    | 1.6e-2, 0.34, 1.05         | 6         |          |

#### The same scatter under AMD's Windows driver, prompt 2 included

Measured 2026-12-27 on the same integrated GPU model under AMD's Windows driver
26.12.1 (Raphael, `Vulkan1`), gemma-3-1b `Q4_K_M`, because the release gate on
the production code of `dbc3dd9a1` left the Int8 row there on prompt 1 and on
prompt 2. The same method, on 17 files: the original and 16 perturbed ones
(Python's `random.Random(seed)`, seeds 2 to 17, so not the files above), each
run on an older build (`70cb7b8ec`) and a newer one (`e1a9bd342`). "Outside"
here is past any bound of the Int8 row, cosine and logit deviation included.
Configuration `gpu`:

| Prompt | Run                     | Phase   | Mean KL: min, median, max | Over 2.7e-2 | Worst KL: min, median, max | Over 0.52 | Outside  |
| ------ | ----------------------- | ------- | ------------------------- | ----------- | -------------------------- | --------- | -------- |
| 1      | `70cb7b8ec`             | prefill | 5.66e-3, 1.57e-2, 1.00e-1 | 7           | 1.40e-2, 1.43e-1, 9.96e-1  | 4         | 7 of 17  |
| 1      | `e1a9bd342`             | prefill | 5.18e-3, 3.71e-2, 8.60e-2 | 9           | 1.59e-2, 2.31e-1, 7.11e-1  | 3         | 9 of 17  |
| 1      | the CPU's own int8 path | prefill | 7.40e-2, 1.20e-1, 1.36e-1 | 17          | 5.46e-1, 1.28, 1.44        | 17        | 17 of 17 |
| 1      | `70cb7b8ec`             | decode  | 4.54e-3, 1.38e-2, 7.43e-2 | 6           | 2.78e-2, 1.17e-1, 4.71e-1  | 0         | 6 of 17  |
| 1      | `e1a9bd342`             | decode  | 4.42e-3, 3.69e-2, 8.24e-2 | 9           | 2.18e-2, 2.45e-1, 5.48e-1  | 3         | 9 of 17  |
| 1      | the CPU's own int8 path | decode  | 4.81e-2, 5.47e-2, 1.23e-1 | 17          | 2.53e-1, 3.74e-1, 1.41     | 2         | 17 of 17 |
| 2      | `70cb7b8ec`             | prefill | 4.89e-3, 1.34e-2, 7.91e-2 | 5           | 4.78e-2, 1.81e-1, 7.42e-1  | 5         | 7 of 17  |
| 2      | `e1a9bd342`             | prefill | 5.60e-3, 1.58e-2, 7.57e-2 | 5           | 1.01e-1, 2.21e-1, 6.81e-1  | 5         | 7 of 17  |
| 2      | the CPU's own int8 path | prefill | 9.94e-3, 1.78e-2, 7.74e-2 | 3           | 1.23e-1, 3.58e-1, 9.31e-1  | 7         | 8 of 17  |
| 2      | `70cb7b8ec`             | decode  | 6.39e-4, 5.45e-3, 2.09e-2 | 0           | 4.56e-3, 1.48e-1, 5.66e-1  | 1         | 4 of 17  |
| 2      | `e1a9bd342`             | decode  | 7.35e-4, 9.08e-3, 1.95e-2 | 0           | 6.08e-3, 2.34e-1, 4.84e-1  | 0         | 4 of 17  |
| 2      | the CPU's own int8 path | decode  | 1.21e-3, 1.67e-3, 2.05e-2 | 0           | 1.09e-2, 2.39e-2, 3.78e-1  | 0         | 1 of 17  |

- **No difference between the builds shows on either prompt.** Paired by file,
  the newer build's mean KL is 1.15 times the older one's in prompt 1's prefill
  (p = 0.72) and 1.26 times in its decode (p = 0.51), 1.02 (p = 0.94) and 0.95
  (p = 0.91) on prompt 2 (geometric means; two-sided test of random swaps within
  the pairs). The unchanged file is inside the row on the older build and
  outside on the newer one, on both prompts: one draw each.
- **Prompt 1 leaves the row on every file on the CPU's own int8 path**, further
  out than the card's typical file. On prompt 2 that path is no worse than the
  card.
- **`gpu-float-ub32`, prompt 2, prefill worst KL (position 115 in the gate run):
  the limit of 1.0666e-4 lies inside the scatter of both builds.** Over it are 3
  of 17 files on the older build (largest 1.54e-4) and 4 of 17 on the newer one
  (largest 1.65e-4), p = 0.76, so the gate's 1.2064e-4 there is no regression to
  bisect.
- **What this does not show:** a small worsening, which 17 pairs would miss.

#### The same scatter on the RX 7900 XTX

Measured 2026-12-27 on the RX 7900 XTX (`Vulkan0`, RADV, Mesa 26.3.3), because
the release gate at `dbc3dd9a1` left the Int8 row there on prompt 1's decode
(`gpu` and `gpu-ub32`, mean KL 2.8604e-2 over 2.7e-2). The method and the 24
files of "How far one ulp moves the 33-token prompt" (seeds 2 to 25),
configuration `gpu`, prompt 1, on an older build (`609079840`) and a newer one
(`dbc3dd9a1`):

| Run                     | Phase   | Mean KL: min, median, max | Over 2.7e-2 | Worst KL: min, median, max | Over 0.52 | Outside  |
| ----------------------- | ------- | ------------------------- | ----------- | -------------------------- | --------- | -------- |
| `609079840`             | prefill | 1.82e-4, 2.85e-4, 4.36e-4 | 0           | 3.50e-3, 5.69e-3, 9.33e-3  | 0         | 0 of 24  |
| `dbc3dd9a1`             | prefill | 1.71e-5, 2.08e-4, 3.63e-4 | 0           | 1.80e-4, 4.18e-3, 7.54e-3  | 0         | 0 of 24  |
| `609079840`             | decode  | 1.49e-3, 5.95e-3, 6.00e-2 | 2           | 9.03e-3, 4.97e-2, 4.27e-1  | 0         | 2 of 24  |
| `dbc3dd9a1`             | decode  | 2.14e-3, 4.69e-3, 2.83e-2 | 1           | 8.59e-3, 3.34e-2, 2.31e-1  | 0         | 1 of 24  |
| the CPU's own int8 path | prefill | 1.18e-2, 1.25e-1, 1.43e-1 | 23          | 4.45e-2, 1.27, 1.55        | 23        | 23 of 24 |
| the CPU's own int8 path | decode  | 6.38e-3, 5.63e-2, 7.49e-2 | 23          | 4.45e-2, 3.30e-1, 5.14e-1  | 0         | 23 of 24 |

- **No worsening shows in the decode.** Paired by file, p = 0.86 (Wilcoxon
  signed rank on the log of the mean KL, two-sided), and it is the higher one on
  10 of 24 files. The unchanged file, not counted in the table, goes from 2.7e-3
  to 2.86e-2; both builds leave the row on other files.
- **The prefill moved, towards the reference:** the newer build is lower on 17
  of 24 files (p = 0.004), and both are far inside the row.
- **By the rule fixed before the runs this is "undecided", not "sensitivity"**,
  which asked for p of 0.05 or more and files on both sides of the row in both
  phases. The prefill meets neither. The decode, the phase that failed the gate,
  meets both.
- **What this does not show:** a small worsening, which 24 pairs would miss, and
  anything about prompt 2.

### f16 subnormal activation scales

`quant_q8` stores each block's scale `amax / 127` as f16, so a block whose
largest magnitude is under about 7.75e-3 gets an f16 subnormal scale. On the
gate's prompts only the 33-token one reaches such blocks, in its decode rows
(first at position 40, by the NaN build above). SPIR-V lets a driver flush f16
subnormals to zero where no denormal mode is declared, and infr declares none
(the one float-controls mode it declares is round-to-nearest, armed by a probe,
`arm_f16_rounding`). A flushed scale drops its block from every int8 dot. Both
AMD devices keep them. A scratch build that flushed them at the store (the int8
kernels unchanged) left the prefill as it was on both devices and took the
33-token prompt's decode mean from 9.18e-3 to 3.96e-2 (worst 0.562) on the
integrated GPU and from 8.27e-3 to 1.72e-2 (worst 0.225) on the 7900 XTX: a
driver that flushes them loses decode accuracy on this model.

Raising such a scale to f16's least normal value (2^-14) removes the hazard but
loses precision on those blocks, and on gemma-3 it moved the figures as the
previous section gives; it was not kept. What keeps the precision on a flushing
driver is the float-controls `DenormPreserve` mode for 16-bit floats on the
kernels that store and read the scales, armed only where a probe shows the
driver flushing (as the rounding mode is), so that every other device keeps its
modules; not built
([`gemma3-dp4a-int8-left`](../backlog/gemma3-dp4a-int8-left.md)).

**`int8_kernels_keep_f16_subnormal_scales`** (`kq_gemm_tests.rs`, ignored, in
the gate filter through `kind(lib)` of `infr-vulkan`) is the check a device runs
for it: on activations made only of blocks with subnormal scales, every stored
scale is f16's rounding of `amax / 127` (within one unit, never zero), and the
dense `mmq` GEMM, the dp4a K-quant GEMM and the `mmv_mw` decode GEMV match the
f64 decomposition from those codes and scales within 1e-5 of the term sum (worst
measured 1.1e-7). It passes on both AMD devices. Red runs: with the quantizer
flushing the scale at its store, it fails on the stored scale (`0x0000` where
f16 rounds to `0x039d`); with only the Q4_K dense `mmq` GEMM flushing it on
read, on that GEMM's decomposition (0.0619 against −0.0022), both on both
devices.

On Intel (RPL-U, Mesa 26.3.1 ANV, run by the Intel session on an earlier build
of this test, before the branch was rebased) the test passes with every int8
kernel run, worst error over the term sum 9.6e-8: ANV keeps f16 subnormal
scales, so they do not explain Intel's larger figures.

### Two int8 codes per activation (`gemm.mmq_lo`)

Built from the simulation above, as the Vulkan tuning parameter
`gemm.mmq_lo@<format>` (off by default for all 18 `MMQ_DTYPES`; unqualified
`INFR_TUNE=gemm.mmq_lo=true` or `--set kernels.vulkan.tune.gemm.mmq_lo=true`
turns it on for every format; the class row `intel-xe-lp-anv-integrated-mmq-lo`
turns it on for integrated Intel Xe1 under Mesa ANV, where one code was measured
outside the bounds for gemma-3, while `intel-xe-lp-anv-integrated-mmq-lo-q2-off`
disables `@q2_0` and `@pq2_0` there). The discrete class row
`intel-xe1-discrete-gemm-mmq-lo` turns it on for the 16 other formats on
discrete Intel Xe1 under Mesa ANV, leaving `@q2_0` and `@pq2_0` off because both
pass their gates on one code there and two codes cost speed.

`quant_q8`'s `-DLO` build rounds a block's scale `amax/127` up to a value f16
holds (`dact`; a subnormal one up to its own grid; past f16's largest finite
value it keeps the plain build's rounding, so 65504 below 65520 and inf from
there), rounds the first code against it, adds a second int8 code per element
for the remainder on a fixed step of `dact / QUANT_Q8_LO_DIV` (never stored, so
no f16 subnormal coarsens it), and writes as `slo`, in f32, the second codes'
sum, so a format whose weights carry a min (Q4_K, Q5_K, Q4_1, Q5_1) gets its min
term to f32 rounding too. The non-coopmat tier's `NcGemm::Mmq` arm
(`nc_prefill_gemm`) then runs a `-DACT_LO` build of its GEMM, which stages the
second code beside the first and dots both against each staged weight tile: the
Q4_K, Q5_K, Q6_K, Q4_1, Q5_1, Q5_0, Q8_0, Q4_0 and IQ4_XS `mmq` tiles, and the
dp4a K-quant GEMM (Q4_K, Q5_K, Q6_K) where its shared memory
(`dp4a_kq_lo_shared_bytes`) fits the device. The formats without a `-DACT_LO`
build, all without a block-sum term, run their plain GEMM once per code and add
the second output scaled by `1/QUANT_Q8_LO_DIV`. A Q8_0 `Linear` that no tile
fits and `mmv_mrow.untiled_int8` keeps int8 takes both codes too, in the
multi-row GEMV's `-DROW_TILES -DACT_LO` build. Cooperative-matrix devices, the
CPU, the decode GEMVs and the routed experts' GEMMs are untouched.

On the Arc A750 (Vulkan0, Mesa ANV 26.3.3), the row costs speed; its reason is
accuracy: the deep Qwen3 test. At 8,192 tokens `gpu_deep_tolerance_qwen3` fails
on Int8 prefill `logit_dev_max` with the previous defaults in both builds:
216.1% of the 2.9000e-02 limit on `33035fed` (release `gpu_tolerance` binary of
`0e2bf516`, a commit on the contributor's fork, not in this repo, based on
`33035fed`), 145.6% on `2da866610` (release `gpu_tolerance` binary of
`16590e76d`, a commit on the contributor's fork, not in this repo, based on
`2da866610`); `54af6cea` lies between them, the likely reason, not isolated;
#191 and #194. With one code
(`INFR_TUNE=gemm.dp4a_kq=false,gemm.mmq_wide=128x64,gemm.mmq_lo=false`) the
figure is 3.2076e-02 = 110.6% on `2da866610` (the `16590e76d` binary); the other
limits pass and all 89 tokens above the 1.000-nat margin agree. The rows pass at
4.2% on `33035fed` (the `0e2bf516` binary; 1.2315e-03) and 6.3% on `2da866610`
(the `16590e76d` binary; 1.8177e-03; closest figure 79.7%, Float prefill
`logit_dev_max` 1.9923e-03 <= 2.5000e-03). This is one model at one depth,
against a limit measured at 16,384 tokens. One code misses it by 10.6% on one
build, and this figure moved by a third between two builds with the previous
defaults, so one code may pass on another. Two codes stayed at 4.2% and 6.3%. On
the computed bounds one code misses as well, in the int8 run of the deep
Qwen3.5-0.8B test at 8,192 tokens, which two codes pass; the float runs were not
scored ([figures](../kernel-tuning/gemm.md#gemmmmq_loformat)). The row costs 29%
to 43% of prefill speed at d0 and 4% to 22% at depth.

Gemma-3's 33-token prompt is the scatter above ("How far one ulp moves the
33-token prompt"): `gpu_seam_tolerance_gemma3` with the previous defaults
(`INFR_TUNE=gemm.dp4a_kq=true,gemm.mmq_wide=off,gemm.mmq_lo=false`; #194's
`attn_decode.short_pipeline=hd128` row stays on) failed on `33035fed` (the
`0e2bf516` binary; Int8 prompt 1 prefill KL max 6.9442e-1, mean 7.6321e-2;
decode mean 5.8608e-2) and passes on `2da866610` (the `16590e76d` binary;
prefill KL max 3.0103e-1, mean 1.6048e-2; decode mean 2.2470e-02 = 83.2% of
limit); `54af6cea` lies between them, the likely reason, not isolated. On
`2da866610` (the `16590e76d` binary), all three arms pass: the rows (default
tuning, which selects the row) at 43.0% closest (`FloatNoCoopmat` decode
`logit_dev_max` 5.1606e-03 <= 1.2000e-02); the previous defaults and the
one-code arm
(`INFR_TUNE=gemm.dp4a_kq=false,gemm.mmq_wide=128x64,gemm.mmq_lo=false`) at 83.2%
(`Int8` decode `kl_mean` 2.2470e-02 <= 2.7000e-02). On prompt 1 the prefill mean
is about 1,800 times smaller with two codes (8.9262e-06 against 1.6048e-02; rows
prefill KL max 1.7802e-04, decode mean 5.0483e-03 = 18.7%). The 33-token prompt
reaches neither the dp4a K-quant tile (past `gemm.dp4a_kq_min_rows` = 64 rows)
nor the wide tile (`gemm.mmq_wide_min_m` = 65), so both one-code arms run the
same 64x64 one-code tile: prompt 1 compares one code with two and nothing else.
The deep Qwen3 test is the one that separates all three arms.

Both `gpu_seam_tolerance_bonsai2_pq2_0` and `gpu_seam_tolerance_bonsai2`
(`Q2_0`) pass on the A750 on one code (the `16590e76d` binary): PQ2_0 closest
KvQ8 decode `logit_dev_max` 1.7921e-03 <= 3.1000e-03 = 57.8% of limit; Q2_0
1.7921e-03 <= 2.7000e-03 = 66.4%, and the control with the previous defaults
gives the same 66.4%; the row leaves both formats on one code because both pass
there and two codes cost speed, as on integrated Xe1. `mmq_lo` leaves `Q2_0` on
one code, and the wide tile does take its prefill. Bonsai 2 `Q2_0` passes with
and without the rows, all printed figures equal (the wide one-code tile gives
the same result as the 64x64 one here). On `33035fed` (the `0e2bf516` binary)
`Q2_0` failed its `gpu` prompt 2 Int8 decode row (`kl_max` 1.1091e-02 over
5.9e-3, mean 4.0159e-4 over 3.4e-4, top-k cosine 0.996275 under 0.9964) and on
`2da866610` (the `16590e76d` binary) it passes (`kl_max` 6.3018e-4, mean
9.9916e-5, cosine 0.999356); `54af6cea` lies between them, not isolated
(`backlog/mx550-bonsai2-decode-bound.md` has the same figures).

The later gates on the same `16590e76d` binary pass with the rows:
`gpu_seam_tolerance_qwen35`, closest `Int8` decode `logit_dev_max` 1.6701e-02 <=
2.7000e-02 = 61.9% (`gpu-ub32` prompt 2; four `UNEXPECTED` shadow lines for
mixed prefill); `gpu_seam_tolerance_lfm3_q4`, closest `Int8` prefill
`logit_dev_max` 3.0629e-02 <= 6.5000e-02 = 47.1% (four `UNEXPECTED` shadow lines
for mixed prefill); and `gpu_deep_tolerance_qwen35` at 8,192 tokens, closest
`Int8` decode `logit_dev_max` 1.0027e-02 <= 2.4000e-02 = 41.8%. On this card
those shadow lines are only logged. `gpu_deep_tolerance_gemma3` at 8,192 tokens
fails in all three arms, least with the rows (Int8 prompt 0, 8,257 tokens):

| Arm               | Prefill KL max | Prefill KL mean | Decode KL max | Decode KL mean |
| ----------------- | -------------- | --------------- | ------------- | -------------- |
| the rows          | 1.6779e-05     | 8.3612e-07      | 2.4625e-01    | 8.3483e-03     |
| previous defaults | 4.1428e-02     | 2.1416e-03      | 4.0204e-01    | 1.3941e-02     |
| one code          | 2.9393e-02     | 1.8260e-03      | 6.7084e-01    | 2.3018e-02     |

The decode limits are 2.0000e-01 max and 6.6000e-03 mean; nearly all of the
decode miss is at position 8275, and the one-code arm also misses
`logit_dev_max` there (1.0062e-01 over 9.3000e-02). The deep row's limits were
set at 16,384 tokens; the card has now run it there on a 16,449-token prompt,
where the rows and the previous defaults both pass: the rows measure prefill KL
max 1.2393e-5, decode KL max 2.7003e-3 and mean 1.8935e-4, and the previous
defaults 3.2952e-2, 3.9976e-3 and 3.4540e-4, against limits 2.0e-1 and 6.6e-3.
The 8,192-token failure is one position (8275), not a drift with depth.

`gpu_seam_tolerance_bonsai2_ptq1_0` and `gpu_seam_tolerance_bonsai_q1_0` fail
with and without the rows on a Float-only row (the A750 runs Int8); the
maintainer landed Int8 rows for both in `b000d2eaf`, after this run.

**Op level** (`two_code_gemms_match_the_exact_dot`, `kq_gemm_tests.rs`): on rows
of four kinds (gemma-3-like outliers over five decades; all-positive rows with
large block sums at three magnitudes; positive rows at 1e-3 and 1e-4, whose
scales are f16 subnormals; mixed signs at 5e-3) and weights with a quantized
model's mins (about half the block's range), every format and path the tier runs
is held to its f64 decomposition within 1e-6 of the term sum, the min term taken
on the block sum of the reconstructed codes rather than on the stored sums
(worst measured 2.9e-7), and two codes to the exact f64 dot of the f32
activations at least 100 times closer than one code over the whole output.
`DEC_TOL` (1e-6) and `LO_GAIN` (100) are fixed regression limits at this
fixture's K = 512, not computed bounds. Measured gain, the same on both AMD
devices to a unit: Q4_K 161, Q5_K 145, Q6_K 285, Q5_0 219, Q8_0 235, Q4_0 196
(plain and two-pass), Q4_1 346, Q5_1 263 (the same for each path of a format on
AMD); on the A750 only, Q4_0's fused leg 196 and IQ4_XS's legs 279 each. On the
Arc A750 the Q4_0 fused leg measures 5.0217e-5 against the exact dot to the
two-pass arm's 5.0222e-5 (ratio 1.000, fused not worse), and 8.86e-8 against the
f64 decomposition to 7.58e-8 (ratio 1.168, 16.8% worse, both inside 1e-6); the
IQ4_XS fused leg measures 5.6182e-5 to the two-pass arm's 5.6182e-5 (ratio
1.000) and 1.02e-7 to 1.12e-7 on the decomposition (ratio 0.912, fused better),
both inside 1e-6. The test also holds the stored sums directly, block by block:
`sact` and `slo` are each the sum of the downloaded codes, exactly. Red runs,
each a scratch build of the shader, on the first build (`slo` in f16, the
decomposition read from the stored sums): the scale rounded to the nearest
instead of up (the second code then saturates where a subnormal scale rounds
down) failed all fifteen paths (Q4_K gain 23, Q6_K 38); a second code left zero
failed all fifteen (gain 1); the fused Q4_K tile without the second code's min
term missed its decomposition (7.4195 against 7.4112). For Q4_0's fused tile
four scratch builds fail the decomposition assertion on the figure at row 0 col
0 (got against 0.029803754): the second code left out (0.029142743), the second
code dotted from `As` in place of `As2` (0.02925747), `qsum2` not cleared per
block (0.030860761), and `1/254` left out (0.19704022). For IQ4_XS's fused tile,
four scratch builds fail the same decomposition assertion on the figure at row 0
col 0 (got against 1.587922884, term sum 37.224392): the second code left out
(1.806822), the second code dotted from `As` in place of `As2` (1.8139353),
`qsum2` not cleared per block (1.3991374), and `1/254` left out (-53.79355);
taking the second code's term on the next sub-block's scale fails there too
(2.1414144). No tolerance gate runs a Q4_0 or IQ4_XS model; the exact-dot kernel
tests carry their accuracy evidence. `gpu_seam_matches_cpu_qwen3_iq4xs` passes
on the A750 and its prompt builds `native_gemm_mmq_iq4_xs_lo`, so that seam
check covers this build. A 256-token greedy smoke of Q4_0 and IQ4_XS on
Qwen3-0.6B at 22 and 3,949 tokens gives the same text with `INFR_FULL_BARRIER=1`
and without; against two passes, three of the four texts part after 11 to 45
tokens, at near ties, because the last prompt token and the reply tokens decode
on one int8 code. With that last token decoded in float, the two routes agree
within 0.009 nat on the top five tokens, and both are within 0.014 of an
all-float run (one code 0.14 to 0.32).

`two_code_quantizer_matches_the_plain_one_at_f16_range_edges` holds the `-DLO`
quantizer to the plain one where rounding the scale up cannot hold: a block with
`amax/127` = 65510 gets 65504 from both, and blocks holding an inf, one NaN, or
only NaNs get the plain build's scale class (inf, finite, NaN on both AMD
devices: their subgroup max drops a single NaN). Through the Q8_0 GEMM each
output is finite where the one-code output is, and the 65510 block's row comes
much closer to the exact dot than one code (1.7e-6 against 3.7e-4 of the term
sum). Red runs: the old `f16_ceil` gives that block inf where the plain build
gives 65504, and reads the all-NaN block's scale as -0.0; keeping `f16_ceil`'s
guard but not the 65504 clamp leaves the row at 9.2e-5, four times closer than
one code where the test asks ten. A block of 32 elements of 3000, whose sum
(about 96000) is past f16's range, stores its code sum like any other; through
the Q4_1 GEMM (which adds the sum times the weight min) both builds' outputs are
finite, and two codes come at least 10 times closer to the exact dot than one.

`quant_q8_hi_split_block_at_f16s_largest_scale` holds the outlier quantizer
(`-DHI`) to its rule at the same edge: a split block whose rest has `amax/127` =
65510 stores 65504 and takes the outlier's remainder against it, so the code
times the scale plus the remainder is the outlier again. With `f16_ceil` alone
it stored 65504 but took the remainder against 65510, 4.6e-6 of the outlier off.

`two_code_linear.rs` drives the parameter through the adapter
(`nc_prefill_gemm`): a prefill `Op::Linear` on the non-coopmat tier, the
parameter on against off, for four formats with a `-DACT_LO` build (Q8_0, Q5_K,
Q4_0, IQ4_XS) and two that take the two-pass arm (Q3_K, IQ4_NL). Two codes
measure 309, 205 and 247 times closer to the exact dot than one for Q8_0, Q5_K
and Q3_K on both AMD devices, and 233 (Q4_0), 151 (IQ4_XS) and 249 (IQ4_NL) on
the A750, the same three gains as on the Raphael iGPU under RADV. The test also
checks the route: the two-code quantizer for every format, and `add_scaled` and
no two-code GEMM for Q3_K and IQ4_NL. With the parameter ignored in the adapter
it stops at Q8_0 with "the two-code quantizer did not run".

The tests need a device with a packed int8 dot, and skip where it is off.

**Accuracy end to end**: `measure_gpu_tolerance` (`INFR_TOL_ONLY=gpu`, reference
cache on), the `gpu` configuration with `INFR_TUNE=gemm.mmq_lo=false` (one code,
the first build, based on `main` at `3cadb520`; this round does not change the
one-code path) and `=true` (two codes, the `slo`-in-f32 build, based on `main`
at `53d15f19`), mean KL (worst) against the CPU reference per prompt. Integrated
GPU (AMD Windows driver 2.0.353) and RX 7900 XTX with `INFR_NO_COOPMAT=1`:

| Model, prompt          | Device               | prefill, one code | prefill, two codes | decode, one code  | decode, two codes |
| ---------------------- | -------------------- | ----------------- | ------------------ | ----------------- | ----------------- |
| gemma-3-1b, 12 tokens  | integrated           | 6.34e-3 (1.76e-2) | 9.44e-7 (3.75e-6)  | 4.72e-3 (1.02e-2) | 2.65e-4 (6.44e-4) |
| gemma-3-1b, 33 tokens  | integrated           | 6.00e-3 (2.35e-2) | 2.19e-5 (5.08e-4)  | 6.35e-3 (2.72e-2) | 1.51e-2 (1.30e-1) |
| gemma-3-1b, 180 tokens | integrated           | 9.06e-3 (1.91e-1) | 1.53e-6 (1.72e-5)  | 1.73e-3 (4.07e-2) | 9.09e-5 (8.00e-4) |
| gemma-3-1b, 12 tokens  | 7900 XTX, no coopmat | 7.14e-3 (1.56e-2) | 2.38e-6 (1.05e-5)  | 4.37e-3 (9.19e-3) | 2.91e-4 (1.08e-3) |
| gemma-3-1b, 33 tokens  | 7900 XTX, no coopmat | 5.97e-2 (3.60e-1) | 2.87e-5 (6.33e-4)  | 4.93e-2 (3.02e-1) | 2.22e-3 (1.68e-2) |
| gemma-3-1b, 180 tokens | 7900 XTX, no coopmat | 5.31e-3 (1.15e-1) | 1.64e-6 (1.40e-5)  | 5.73e-4 (3.87e-3) | 9.51e-5 (9.79e-4) |
| Qwen3-1.7B, prompt 0   | integrated           | 6.05e-4 (2.14e-3) | 1.25e-4 (2.66e-4)  | 3.15e-4 (2.47e-3) | 3.06e-4 (3.16e-3) |
| Qwen3-1.7B, prompt 1   | integrated           | 9.15e-4 (5.10e-3) | 3.50e-7 (1.38e-6)  | 1.23e-3 (5.09e-3) | 1.25e-3 (3.81e-3) |
| Qwen3-1.7B, prompt 2   | integrated           | 1.60e-3 (3.19e-2) | 6.43e-7 (7.92e-6)  | 1.60e-3 (1.07e-2) | 1.85e-3 (2.98e-2) |
| Qwen3-1.7B, prompt 0   | 7900 XTX, no coopmat | 1.00e-3 (2.59e-3) | 1.46e-4 (3.80e-4)  | 3.20e-4 (2.63e-3) | 3.81e-4 (6.62e-3) |
| Qwen3-1.7B, prompt 1   | 7900 XTX, no coopmat | 7.08e-4 (2.23e-3) | 2.75e-7 (1.09e-6)  | 1.52e-3 (5.29e-3) | 1.38e-3 (4.82e-3) |
| Qwen3-1.7B, prompt 2   | 7900 XTX, no coopmat | 2.04e-3 (7.99e-2) | 5.97e-7 (2.70e-6)  | 1.01e-3 (5.51e-3) | 1.35e-3 (2.55e-2) |

With two codes the prefill rows drop to the float runs' order or below on both
models and both devices; gemma-3 on the 7900 XTX without coopmat, outside its
Int8 row on one code (33-token prompt, 5.97e-2 over 2.7e-2), sits at 2.87e-5.
The decode rows keep the one-code decode GEMVs, and on gemma-3's 33-token prompt
on the integrated GPU they measure higher with two codes than with one (1.51e-2
against 6.35e-3, still under the row's 2.7e-2 mean bound): the decode attends to
a more exact KV through the same one-code GEMVs, and these figures move by that
much between computations of equal accuracy ("How unsteady these figures are").
Qwen3-1.7B (Q4_K/Q6_K, the dp4a K-quant GEMM) had no tolerance row then; it was
within the Int8 bounds of the other models on one code already in mean KL (its
worst KL, below, is above them). Its Int8 row, set 2026-11-29
([The table](../testing/gpu-tolerance.md#the-table)), takes its steady KL bound
from the same one-code path on the 7900 XTX without coopmat, which measured the
same 7.99e-2 on 2026-11-29.

**The fused builds against the two-pass ones.** The first build ran gemma-3 3 to
7 times worse with its fused tiles than with two plain passes, but that build
had the min-term and subnormal-step defects above, which the two paths did not
share in equal measure. With the fixes, a scratch build that sends the formats
without a block sum (gemma-3's Q5_0, Q8_0 and Q6_K Linears) through two plain
passes and keeps Q4_K fused gives, against the fused build (both with `slo` in
f16; `infr tune check`, 33-token prompt, prefill mean): 6.46e-5 against 1.09e-4
on the integrated GPU and 3.85e-5 against 1.04e-5 on the 7900 XTX without
coopmat; on the 180-token prompt 1.32e-6 against 2.09e-6 and 2.20e-6 against
1.93e-6. The order flips between devices and both sit far below every bound, so
the fused accumulation is no worse than summing apart; nothing to fix.

**Speed** (`infr bench <model> --dev <dev> -r 3 --json`, `-p 512 -n 0` and
`-p 0 -n 128`, six rounds alternating the order of `main` and the two-code arm,
each arm rotating two copies of its binary, then two rounds of `main` with
`--set kernels.vulkan.i8_dot=false`; medians of the rounds' averages, t/s; total
CPU load 4 to 10% throughout). `main` is `0006fdb3` (one code; its one change
past the branch's base then is an Intel class row, which neither device
matches); the two-code arm is the first build, based on `main` at `3cadb520`,
with `--set kernels.vulkan.tune.gemm.mmq_lo=true`. Same AMD driver as above:

| Device               | Model             | Test  | one code | two codes        | int8 off        |
| -------------------- | ----------------- | ----- | -------- | ---------------- | --------------- |
| integrated           | Qwen3-1.7B Q4_K_M | pp512 | 229.59   | 138.07 (−39.9%)  | 10.21 (−95.6%)  |
| integrated           | Qwen3-1.7B Q4_K_M | tg128 | 26.75    | 26.74 (−0.0%)    | 8.35 (−68.8%)   |
| integrated           | gemma-3-1b Q4_K_M | pp512 | 234.80   | 180.09 (−23.3%)  | 15.55 (−93.4%)  |
| integrated           | gemma-3-1b Q4_K_M | tg128 | 20.20    | 20.19 (−0.1%)    | 11.07 (−45.2%)  |
| 7900 XTX, no coopmat | Qwen3-1.7B Q4_K_M | pp512 | 9586.22  | 5329.60 (−44.4%) | 601.29 (−93.7%) |
| 7900 XTX, no coopmat | Qwen3-1.7B Q4_K_M | tg128 | 457.82   | 454.42 (−0.7%)   | 332.19 (−27.4%) |
| 7900 XTX, no coopmat | gemma-3-1b Q4_K_M | pp512 | 11813.67 | 8063.79 (−31.7%) | 825.93 (−93.0%) |
| 7900 XTX, no coopmat | gemma-3-1b Q4_K_M | tg128 | 420.87   | 420.88 (+0.0%)   | 365.78 (−13.1%) |

The cost is the second int8 dot in the prefill GEMMs; decode does not change,
since its GEMVs keep one code. Against turning the int8 dot off, which is what
the Intel class row did before it was swapped for this parameter, two codes keep
most of the prefill speed. That is why the parameter is per device: on where one
code fails the bounds, off where it passes. The same cost under RADV, and what
switching it on for some formats only does, is in "How far one ulp moves the
33-token prompt" above.

That table is the build with `slo` in f16. Storing it in f32 was measured
against it on pp512 (same command, two codes on, six rounds alternating the two
builds, two copies of each rotated; the f16 build based on `main` at `3cadb520`,
the f32 one based on `53d15f19`, whose other changes past that base reach Intel
only). Medians, t/s: Qwen3-1.7B 137.29 to 134.19 (−2.3%) and gemma-3-1b 179.07
to 178.44 (−0.3%) on the integrated GPU; 5334.25 to 5303.63 (−0.6%) and 8041.02
to 8073.75 (+0.4%) on the 7900 XTX without coopmat. The integrated GPU's runs
were not in a quiet window (total CPU load 6 to 42% between rounds, against 5 to
11% for the 7900 XTX's). Re-run under the machine-wide perf lock
(`agent-lock perf`, the same command, six rounds, total CPU load 1.5 to 9.1%),
the f16 build based on `main` at `3cadb520` against the branch tip based on
`2ce44bc1`: Qwen3-1.7B 138.87 to 135.22 t/s (−2.6%; ranges 138.21 to 138.97 and
134.32 to 135.42, not overlapping). The cost is real on that device; the two
builds also differ by `main`'s changes between their bases, which were not
separated out.
