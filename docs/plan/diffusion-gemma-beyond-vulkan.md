# DiffusionGemma beyond the current Vulkan path

Date: 2026-12-31. Tracking issue:
[#224](https://github.com/kryptic-sh/infr/issues/224). Companion of
[metal-diffusion-gemma-perf](metal-diffusion-gemma-perf.md), which brings Metal
up to the Vulkan path; this plan takes both past it. Model background:
[`models/diffusion-gemma.md`](../models/diffusion-gemma.md).

Every slice is designed on the RX 7900 XTX (RADV) and written so the same idea
ports to Metal; each says how. Each ships through coder + reviewer, keeps the
DiffusionGemma checks green (`gpu_seam_matches_cpu_diffusion_gemma*`,
`gpu_seam_tolerance_diffusion_gemma`,
`gpu_seam_tolerance_synthetic_diffusion_gemma`,
`synthetic_diffusion_gemma_emulated_gate_and_refcache_query`,
`eb_sample_parity`, `dg_eb_sample_matches_host_reference`; bounds in
[`testing/gpu-tolerance.md`](../testing/gpu-tolerance.md)) and is measured with
the baseline command below, before and after, on the same machine.

## Baseline (S0, measured)

Machine: RX 7900 XTX, Mesa/RADV 26.3.3, Linux 7.3.11, measured on `main` at
`739fa2f95` (`main` has since moved past that commit), release build,
`unsloth/diffusiongemma-26B-A4B-it-GGUF` `Q4_K_M` (16,806,810,208 bytes, canvas
256, one block, 48 entropy-bound steps), run under
`gatr job --size large --gpu`:

```bash
INFR_PROF_STAGES=1 ./target/release/infr bench --dev Vulkan0 \
  unsloth/diffusiongemma-26B-A4B-it-GGUF -p 0 -n 128 -r 1
INFR_PROF_OPS=1 INFR_PROF_OP_SHAPES=1 ./target/release/infr bench --dev Vulkan0 \
  unsloth/diffusiongemma-26B-A4B-it-GGUF -p 0 -n 128 -r 1
```

| Metric                                      | Value                                 |
| ------------------------------------------- | ------------------------------------- |
| steady step, wall (steps 2–47)              | 104 ms: `exec` 95 ms + `dl` 9 ms      |
| steady in-step parallel (256 / 104 ms)      | ~2460 t/s                             |
| in-step parallel (`256 × 48 / decode secs`) | 1855.5 t/s (includes setup)           |
| gen128, end to end                          | 19.3 t/s, decode 6.63 s (incl. setup) |
| one-time `sc_embT` build (host, in timing)  | 1.03 s                                |
| step 0 `sc` (host f32 `token_embd` table)   | 0.40 s                                |
| first SC step `exec` (pipeline creation)    | 0.184 s                               |
| device time, whole run                      | 4.78 s over 58,895 dispatches         |
| device time per step                        | ~99.7 ms, ~1,230 dispatches           |
| llama.cpp fork `dg-step` ratio              | not measured (fork binary not set up) |

Re-measured 2026-12-31 on `61c38b7cb` (same machine, same two commands,
`gatr perf`, `-r 1`): steady step 104 ms (`exec` 94 ms + `dl` 9 ms), gen128 19.6
t/s (stage run) and 19.9 t/s (ops run), in-step parallel 1884.8 and 1910.5 t/s,
whole-run device time 4.76 s over 58,895 dispatches, `sc_embT` build 1.03 s,
step 0 `sc` 0.429 s. The numbers match this table, as they should: nothing
between `739fa2f95` and `61c38b7cb` touched the Vulkan path (S4e and the Metal
counters labels live in `infr-metal`; the rest is docs).

The headline baseline is the steady step (104 ms, ~2460 t/s in-step parallel).
The 1.43 s of one-time session setup was inside the timed decode at this commit
(22% of it at `-r 1`), so the gen128 and whole-run in-step figures understate
the step rate. The owner has decided setup must not count in bench results. That
is a separate bench change on #224, landing independently of S1–S10: the bench
calls a session `prepare` before the clock (building the one-time host
`token_embd` table, the self-conditioning weights and the denoise plans, plus an
untimed prefill to the timed prompt length) and reports setup on its own line.
Re-measure gen128 and in-step parallel once it lands.

### Top ops (per-op device time, per step = total ÷ 48)

| Op (kernel, shape)                                                        | ms/step | Share | Roofline floor on the 7900 XTX                                             | × off |
| ------------------------------------------------------------------------- | ------- | ----- | -------------------------------------------------------------------------- | ----- |
| `lin_vocab_in` — `sc_embT` F16 `[256×262144]·[262144→2816]`, split-K ×2   | 20.4    | 20.5% | 378 GFLOP → 3.1 ms at 123 TFLOPS f16 (1.74 GB → 1.8 ms); llama.cpp 14.1 ms | 6.6×  |
| `expert_gateup` `i8cm_q4k_xp32` 2816→1408 (704×2), 128 experts, 30 layers | 18.5    | 18.6% | 285 MB/layer → 8.9 ms/step at 960 GB/s                                     | 2.1×  |
| `expert_down` `mmq_q5_0`/`mmq_q8_0` `xp32` 704→2816                       | 10.9    | 10.9% | 174–269 MB/layer → ~6.9 ms/step                                            | 1.6×  |
| Dense projections (`native_gemm_warp_*`, `m=256`; q/k/v/o, FFN)           | 18.2    | 18.3% | 0.8 TFLOP/step → 6.5 ms (f16 and int8 WMMA both ~123 T/s)                  | 2.8×  |
| `native_gemm_warp_q6k_n128_ag` — LM head `m256 2816→262144`               | 7.6     | 7.6%  | 378 GFLOP → 3.1 ms f16 (605 MB weight + 268 MB out → 0.9 ms)               | 2.5×  |
| `dg_eb_sample` (separate submit, 3 passes over `[256, 262144]`)           | 5.6     | 5.6%  | one 268 MB read → 0.28 ms                                                  | 20×   |
| `attn_nc_fa_bidir_hd256` (25) + `_hd512` (5), kv 264                      | 5.4     | 5.4%  | ~39 GFLOP/step (28 hd256 + 11 hd512), K/V L2-resident → 0.3 ms             | >5×   |
| `quant_q8_gather` (MoE activations, per row × expert)                     | 2.5     | 2.5%  | 2048 × 2816 bytes out → ~10 µs/layer                                       | ~8×   |
| `softmax_dyn` (SC softmax, `[256, 262144]`)                               | 1.8     | 1.8%  | 268 MB read + 268 MB write → 0.56 ms                                       | 3.2×  |
| `lin_f32_streamed` router `m256 2816→128`                                 | 1.3     | 1.3%  | 92 MFLOP, 1.4 MB → ~5 µs/layer                                             | ~8×   |
| `rmsnorm` (187/step), `softcap`, `store_f16`, `gelu_mul_fused_q8`         | 3.1     | 3.1%  | elementwise, fusable                                                       | —     |

Whole-step floor: the step streams essentially every weight (256 rows × top-8
touch all 128 experts in every layer), ~16.8 GB, plus the 1.48 GB `sc_embT` and
~1.3 GB of logits traffic: ~19.6 GB → **~20.4 ms at 960 GB/s**, so the steady
104 ms step is ~5× off the floor. The RX 7900 XTX's int8 WMMA peak is ~123 TOPS,
the same as f16 (int4 is ~246), so an int8 route is never a higher compute
ceiling here, only less dequant work and smaller operands. MoE + dense + LM head
are 55% of device time (55.2 ms), ~59% with `quant_q8_gather` and the router;
the self-conditioning chain (`softmax_dyn` + `lin_vocab_in`) and the sampler are
another 28%, and are DiffusionGemma-specific.

Host overhead per step: the whole gap is ~4.3 ms (104 ms wall against 99.7 ms of
device time). Most of it is in `dl`: 9 ms wall against 5.6 ms of `dg_eb_sample`
device time (four buffer allocations, an upload, a submit, three downloads). The
rest is the step's second submit serializing with the host's acceptance and
canvas update.

## What is already done, and ideas declined

- **Prompt K/V across denoise steps** is already cached: pass 1 writes rows
  `0..P` once per block and each step overwrites only `P..P+C`
  (`denoise_forward`). Nothing left to gain.
- **Skipping frozen canvas positions:** declined. The entropy-bound sampler has
  no frozen positions — every position is renoised or resampled each step
  (`denoise_block`), and canvas attention is bidirectional, so every row's
  output depends on every row. Skipping rows would be an approximation the
  reference does not make.
- **MoE routing reuse across steps:** declined. Routing depends on hidden states
  that change every step, and at 256 rows × top-8 all 128 experts are hit, so
  reusing routes would not cut weight traffic.
- **f16 logits storage:** deferred. It would halve ~1.3 GB/step of logits
  traffic (~1 ms) but shifts argmax ties and entropies the sampler reads; after
  S2 and S4 the logits are read about twice, which leaves little to win.

## Slices (build order)

Expected gains are per steady step (104 ms) unless stated. Together S1–S9 target
~52 ms/step (~4,900 t/s steady in-step parallel, ~2.0×).

### S1 — Session start on the GPU: `sc_embT` and the canvas embedding

- **Code:** build `sc_embT` (`build_sc_embt` in `seam/sc.rs`) with a GPU
  dequant-and-transpose kernel from the resident `token_embd` (Q6_K) into the
  F16 `[n_embd, vocab]` buffer, instead of converting the host f32 table and
  uploading 1.48 GB. Gather the canvas rows on the GPU (`embed_gather_q6k`, then
  the `√n_embd` scale) in the denoise graph instead of `canvas_inputs`' host
  gather, so the Vulkan and Metal paths never materialize the 2.95 GB host f32
  table.
- **Expected gain:** −1.43 s per session (1.03 s + 0.40 s); at `-r 1` gen128
  19.3 → 24.6 t/s (128 / (6.63 − 1.43), +27.5%) with no kernel change; ~4.4 GB
  less host RAM.
- **Risk:** low. The f32 → f16 conversion must round the same way as the host
  (`half::f16::from_f32`, round to nearest even); a bitwise compare of the two
  builds is the test.
- **Verified by:** a new test that the GPU-built `sc_embT` is bitwise equal to
  the host build on the synthetic model;
  `gpu_seam_matches_cpu_diffusion_gemma*`; stage timing showing the build line
  under 10 ms.
- **Portability:** Metal pays the same 0.9–1.0 s on #224; the kernel is a plain
  dequant + transpose, backend-agnostic.

### S2 — One-read `dg_eb_sample`, folded into the step's submit

- **Code:** rewrite `dg_eb_sample.comp` as one pass that keeps a running
  `(max, Z, S)` per row and per-chunk `(max, sum)` for 256 fixed chunks, then a
  short second pass that scans only the chunk the CDF draw lands in. Write the
  row's `max` and `Z` out for S4. Move `EbPlan`'s op into the denoise plan (or
  reuse its buffers and record it into the same command buffer) so a step is one
  submit and one small download; allocate the draw/argmax/entropy/sampled
  buffers once per session.
- **Expected gain:** device 5.6 → ~0.6 ms, host `dl` 9 → ~1 ms: ~8 ms/step.
- **Risk:** medium-low. Argmax keeps lowest-index ties, and the CDF inversion
  keeps the chunk order fixed so the draw is deterministic, but the one-pass
  design rescales each per-chunk sum by `exp(m_c − m)` before picking the chunk:
  that changes `Z` and the chunk cumsums, not only the entropy sum order, so a
  draw near a CDF boundary can move. `dg_eb_sample_matches_host_reference`
  asserts the sampled ids exactly (`run_case` in `tests/dg_eb_sample.rs`), and
  the new near-tie/boundary test is judged against that exact assert.
- **Verified by:** `dg_eb_sample_matches_host_reference`, `eb_sample_parity`, a
  new test with near-tie rows and a draw at a chunk boundary.
- **Portability:** Metal's `dg_eb_sample` mirrors the Vulkan shader; the same
  rewrite applies with simdgroup reductions. Metal already pools `dev_dst`
  buffers (`dev_pool`, S4c), so only part of the per-step allocation cost
  applies there.

### S3 — `sc_embT` split-K tuning and an underflow-safe operand

- **Code:** `lin_vocab_in` (`in_f ≥ 65536`, F16 weight) already runs split-K:
  `float_linear` asks `split_k_splits` and records `matmul_native_splitk` with
  `native_gemm_warp_f16_sk`, then `splitk_reduce`. On RADV `split_k_plan` sees
  `narrow_grid = 4 × 22 = 88` workgroups against the fixed window of 128
  (`split_k.scale_by_cu` is off there), so it splits 2 ways: 176 workgroups at K
  = 131072 each. Tune that count on RADV — raise `split_k.fixed_grid` /
  `split_k.max_splits`, or turn `split_k.scale_by_cu` on for RADV after
  measuring it, as the AMD-proprietary row does
  (`split_k_scaling_is_limited_to_the_measured_driver` pins today's window). The
  operand is the second lever: the shader casts the f32 activations straight to
  f16 into `As[]`, and probabilities near 1/vocab land in f16 subnormals or zero
  — an existing precision question, not new to this slice. `gemm.act_scale`
  (default off) only scales rows down past 65504 and does not help underflow,
  and RDNA3 WMMA takes f16/bf16/int8 inputs, so Metal's S4d f32 staging (it uses
  `simdgroup_float8x8`) does not port. Measure a per-row power-of-two upscale
  before the f16 cast, or a bf16 build.
- **Expected gain:** 20.4 → ~4–5 ms: ~15 ms/step, the largest single item
  (llama.cpp's 14.1 ms for this GEMM is the reference; the f16 floor is 3.1 ms).
- **Risk:** low-medium. Changing the split count changes the f32 accumulation
  order; an underflow-safe operand changes the values the GEMM sees, so it must
  stay inside the DG tolerance bounds.
- **Verified by:** a deep-K parity test (`in_f = 262144`, softmax-like rows),
  the DG tolerance tests, and an adapter test asserting
  `VulkanBackend::split_k_splits(256, 262144, 2816)` (or `split_k_plan`) beside
  `split_k_scaling_is_limited_to_the_measured_driver` in
  `adapter/adapter_tests/gemm_choice.rs`. The profile cannot show the count:
  `lin_vocab_in`'s pending `label_next` wins over the shape label, and neither
  `kernel:m{m}:{k}x{n}` nor `splitk_reduce:m{m}:{k}x{n}` encodes the split
  count, so `INFR_PROF_OP_SHAPES` is only for timing and dispatch presence.
- **Portability:** Metal already has this path (`linear_f16_cmm_ks`, S4d) and
  splits 8 ways for this shape (`f16_cmm_ksplit`, `MIN_K = 32768`, max 8)
  against RADV's 2 today; the split-count tuning is Vulkan-side, the
  underflow-safe operand applies to both.

### S4 — Fused self-conditioning softmax and LM-head softcap

- **Code:** the next step's SC softmax uses the same temperature as this step's
  sampler (`prev_temp_inv = temp_inv` in `denoise_block`), so take S2's row
  `max` and `Z` and compute `exp(l·t − m) / Z` while S3's GEMM loads its
  operand. Drop `softmax_dyn` and the 268 MB `probs` buffer. Fold the `softcap`
  into the LM-head GEMM epilogue.
- **Expected gain:** `softmax_dyn` 1.8 ms + `softcap` 0.6 ms + 0.5 GB less
  traffic: ~2.4 ms/step.
- **Risk:** medium-low. Same math with another reduction order; the CPU emulated
  reference must apply softcap where the card does.
- **Verified by:** DG tolerance tests,
  `an_emulated_canvas_step_writes_what_the_card_wrote_op_by_op`, profile showing
  no `softmax_dyn`/`softcap` dispatches.
- **Portability:** backend-agnostic graph change (a fused op or an epilogue flag
  on `Op::Linear`); Metal adds the same epilogue to `linear_f16_cmm_ks`.

### S5 — MoE at ~16 rows per expert, with the Q8 quantize hoisted

- **Code:** 256 rows × top-8 spread over 128 experts is ~16 rows/expert, half a
  `xp32` tile. Add `xp16` builds (or a row-packed tile across experts) of
  `native_gemm_i8cm_q4k` and the `mmq_q5_0`/`mmq_q8_0` down kernels and tune
  their N tiles for weight streaming. Quantize each row to Q8 once, in
  `pre_ffw_norm_2`'s rmsnorm, and gather the quantized rows, instead of
  `quant_q8_gather` per (row, expert) pair (2048 vs 256 rows).
- **Expected gain:** experts 29.4 → ~19 ms (floor ~15.8 ms) and
  `quant_q8_gather` 2.5 → ~0.3 ms: ~12 ms/step.
- **Risk:** low. The Q8 quantization of a row does not depend on which expert
  reads it, so hoisting is bit-identical; tile changes keep the int8 dot order
  per output.
- **Verified by:** the MoE parity tests at `m = 256, top-8, 128 experts`, the DG
  tolerance tests, a `tuning/table.toml` row with ABBA timings.
- **Portability:** Metal's grouped `cmm_id` (S4a) has the same tile question;
  hoisting the quantize is a graph change.

### S6 — Dense projections at `m = 256`

- **Code:** the q/k/v/o and dense-FFN GEMMs run `native_gemm_warp_*` (f16
  coopmat, in-shader dequant) at 2.8× off the f16 floor. Measure the int8
  coopmat route (`native_gemm_i8cm_kq`) and a BM=128 warptile at `m = 256`,
  `N ∈ {2048, 2816, 4096, 4224, 8192}`; pick per shape in the tuning table.
- **Expected gain:** 18.2 → ~9 ms: ~9 ms/step, from the BM=128 warptile and the
  int8 route's cheaper in-shader dequant and half-size operands — not a higher
  compute ceiling (int8 WMMA peaks at the same ~123 TOPS as f16, and the compute
  floor stays 6.5 ms).
- **Risk:** medium for int8 (activations quantized where the f16 path did not —
  check it against the DG precision entry,
  [precision-by-model](precision-by-model.md)); none for a tile change.
- **Verified by:** `gemm_bench` rows for the five shapes, DG tolerance tests,
  ABBA end to end.
- **Portability:** the shape list and the tile choice port to Metal's
  `cmm`/`hmm` selection; the int8 route has no Metal equivalent.

### S7 — LM head at `m = 256`

- **Code:** `m256 2816→262144` Q6_K takes the f16 warp tile at 7.6 ms. Try the
  int8 coopmat Q6_K route and a wider N tile; keep the f32 output written once
  into `sc_ping`. As in S6, int8 cannot raise the ceiling (both WMMA peaks are
  ~123 TOPS, floor 3.1 ms), so the int8 route is worth measuring for its cheaper
  dequant and operand traffic; the wider N tile is the main lever.
- **Expected gain:** 7.6 → ~4 ms: ~3.5 ms/step.
- **Risk:** as S6.
- **Verified by:** `gemm_bench` for the shape, DG tolerance tests.
- **Portability:** as S6.

### S8 — Canvas attention tiles

- **Code:** the canvas mask gives every row the same `[lo, P+C)` range, so a
  query tile of 16–64 canvas rows can share one K/V stream. Tune
  `attn_nc_fa_bidir_hd256`/`_hd512` for this shape (rows 256, kv 264 here,
  growing by 256 per committed block).
- **Expected gain:** 5.4 → ~2 ms at P = 8: ~3 ms/step, more at depth.
- **Risk:** low (sum order within a row's softmax).
- **Verified by:** attention parity tests for the canvas mask at kv 264, 1,024
  and 4,096; profile.
- **Portability:** Metal did the same for hd512 (S4b `q4` tile) and gates it on
  `kv_len ≥ CANVAS_HD512_Q4_MIN_KV_LEN` (512), where it regressed at short
  context; at kv 264 Metal takes the 8-way split kernel
  (`attention_canvas_hd512_f16kv`) instead, which argues for gating the tiled
  kernel on kv length here too and sharing the kv-length choice.

### S9 — A device-resident step loop

- **Code:** after S1 and S2, everything a step needs is on the GPU except the
  acceptance (entropy sort + cumulative bound), the renoise choice and the stop
  test. Move acceptance and the canvas update to a small kernel (256 entries),
  and enqueue step s+1 before the host reads step s's stop flag; on stop,
  discard the extra step.
- **Expected gain:** the remaining host gap, ~1.3 ms/step: the 4.3 ms
  wall-minus-device gap less the ~3 ms S2 removes. The one wasted speculative
  step per block (~1/48 of a block, ~1 ms/step at ~52 ms) roughly cancels it, so
  the net is ~0.
- **Risk:** medium. `accept_by_entropy_bound` sums in f64 with a `total_cmp`
  order; the kernel must reproduce it exactly (f64 on RDNA3; Metal has no f64,
  so it needs an exact alternative or keeps acceptance on the host while still
  overlapping the forward). `denoise_block` draws the step's `u` and `renoise`
  from the shared `rng` that carries into the next block, so pre-drawing for a
  speculative step s+1 and discarding it on stop shifts every later draw unless
  the RNG state is snapshotted before the speculative draw and restored on stop.
- **Verified by:** a test that the GPU loop's canvases match the host loop's for
  every step on the synthetic model at a fixed seed, including the draws of the
  block after a speculative stop; `diffusion_tests`.
- **Portability:** the speculation is backend-agnostic; the f64 sum is not — see
  the risk.

### S10 — `exp_` sparse self-conditioning (off by default)

- **Code:** S2's pass can keep each row's top-K probabilities and the dropped
  mass; `soft = Σ p_k · E_k` over K gathered embedding rows replaces the
  `[256, 262144]` GEMM. Off by default, behind an `exp_` knob.
- **Expected gain:** ~4 ms after S3 (K = 64: ~92 MB of gathers).
- **Risk:** high — not what the reference computes. The error is bounded by
  dropped mass × the largest embedding row norm; measure on the real GGUF before
  anyone turns it on.
- **Verified by:** the bound reported per step, the DG tolerance case run with
  the knob on.
- **Portability:** backend-agnostic.

## Ranked by expected gain

| Slice | Gain per step                       |
| ----- | ----------------------------------- |
| S3    | ~15 ms                              |
| S5    | ~12 ms                              |
| S6    | ~9 ms                               |
| S2    | ~8 ms                               |
| S10   | ~4 ms (experimental)                |
| S7    | ~3.5 ms                             |
| S8    | ~3 ms (more at depth)               |
| S4    | ~2.4 ms                             |
| S9    | ~1.3 ms gross, ~0 net (wasted step) |
| S1    | −1.43 s per session (+27.5%)        |
