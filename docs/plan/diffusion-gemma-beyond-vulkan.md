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

## Waiting on the owner

- **May `exp_` sparse self-conditioning lose accuracy on high-entropy
  canvases?** (S10) It keeps a row's top 64 logits and drops the rest of the
  mass. On a real prompt the error bound was 0.001 to 0.188 and the output
  identical to the dense path; on the bench's random canvases, high-entropy on
  every row, it reached 2.44 (dropped mass 0.373). It takes `gen128` from 28.6
  to 36.6 t/s. Options: accept the loss; a larger `K` (fixed at
  `EXP_SPARSE_SC_K` today); or the dense path for a row whose dropped mass is
  over a threshold. The knob stays off until the owner decides.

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
It landed as `eeb294dba`; re-measured 2026-12-31 on that commit (same machine,
`gatr perf`, `-r 1`): steady step `exec` 95 ms + `dl` 6 ms = 101 ms, gen128 26.2
t/s (ops run) and 26.6 t/s (stage run), in-step parallel 2514.6 and 2554.8 t/s,
setup 1.39 s and 1.40 s reported separately, whole-run device total 4.92 s over
62,017 dispatches (the profile now includes the bench's untimed `prepare` steps
and prefill; the 58,895-dispatch numbers above are the S0 profile without them).

### Top ops (per-op device time, per step = total ÷ 48)

| Op (kernel, shape)                                                                                                                   | ms/step | Share | Roofline floor on the 7900 XTX                                             | × off |
| ------------------------------------------------------------------------------------------------------------------------------------ | ------- | ----- | -------------------------------------------------------------------------- | ----- |
| `lin_vocab_in` — `sc_embT` F16 `[256×262144]·[262144→2816]`; RADV route: FMA-wide F16, split-K ×8 (the plan's coopmat ×2 is off, S3) | 20.4    | 20.5% | 378 GFLOP → 3.1 ms at 123 TFLOPS f16 (1.74 GB → 1.8 ms); llama.cpp 14.1 ms | 6.6×  |
| `expert_gateup` `i8cm_q4k_xp32` 2816→1408 (704×2), 128 experts, 30 layers                                                            | 18.5    | 18.6% | 285 MB/layer → 8.9 ms/step at 960 GB/s                                     | 2.1×  |
| `expert_down` `mmq_q5_0`/`mmq_q8_0` `xp32` 704→2816                                                                                  | 10.9    | 10.9% | 174–269 MB/layer → ~6.9 ms/step                                            | 1.6×  |
| Dense projections (`native_gemm_warp_*`, `m=256`; q/k/v/o, FFN)                                                                      | 18.2    | 18.3% | 0.8 TFLOP/step → 6.5 ms (f16 and int8 WMMA both ~123 T/s)                  | 2.8×  |
| `native_gemm_warp_q6k_n128_ag` — LM head `m256 2816→262144`                                                                          | 7.6     | 7.6%  | 378 GFLOP → 3.1 ms f16 (605 MB weight + 268 MB out → 0.9 ms)               | 2.5×  |
| `dg_eb_sample` (separate submit, 3 passes over `[256, 262144]`)                                                                      | 5.6     | 5.6%  | one 268 MB read → 0.28 ms                                                  | 20×   |
| `attn_nc_fa_bidir_hd256` (25) + `_hd512` (5), kv 264                                                                                 | 5.4     | 5.4%  | ~39 GFLOP/step (28 hd256 + 11 hd512), K/V L2-resident → 0.3 ms             | >5×   |
| `quant_q8_gather` (MoE activations, per row × expert)                                                                                | 2.5     | 2.5%  | 2048 × 2816 bytes out → ~10 µs/layer                                       | ~8×   |
| `softmax_dyn` (SC softmax, `[256, 262144]`)                                                                                          | 1.8     | 1.8%  | 268 MB read + 268 MB write → 0.56 ms                                       | 3.2×  |
| `lin_f32_streamed` router `m256 2816→128`                                                                                            | 1.3     | 1.3%  | 92 MFLOP, 1.4 MB → ~5 µs/layer                                             | ~8×   |
| `rmsnorm` (187/step), `softcap`, `store_f16`, `gelu_mul_fused_q8`                                                                    | 3.1     | 3.1%  | elementwise, fusable                                                       | —     |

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
~66 ms/step (~3,900 t/s steady in-step parallel, ~1.6×); S3 closed at no gain
(measured, see S3), and S4 landed both halves (~1.7 ms/step from the fused SC
softmax, and the LM-head softcap folded into the warp tile's epilogue).

### S1 — Session start on the GPU: `sc_embT` and the canvas embedding

- **Status:** implemented 2026-12-31 on the RX 7900 XTX (RADV 26.3.3,
  `d413e9e4f` plus this change, #224). On Vulkan the DiffusionGemma session
  start now runs on the card: `sc_embT` is built by a dequant-and-transpose
  kernel (`embed_transpose_q6k`) from the resident `token_embd` weight, and the
  denoise graph gathers the canvas rows from that table (`Op::EmbedGather`,
  scale √n_embd, the `use_ids` build) instead of the host gathering them.
  Neither the 2.95 GB host f32 table nor the 1.48 GB host f16 buffer is
  materialized (the new test asserts the host table is still empty after a
  self-conditioned step).
  - **What was added.** `Backend::embed_transpose` (whether this backend builds
    the weight on the device) and `Backend::build_sc_embt` (the dispatch), with
    `check_embed_transpose` holding the geometry the kernel writes: `ne` a
    nonzero multiple of 32 for every dtype (`F32` included — its arm writes
    whole 32-element sub-blocks too), of the dtype's own block for a quantized
    table, and a refusal for a dtype with no block layout (`Exl3`'s zero-block
    sentinel). Vulkan lowers it through `Recorder::embed_transpose` and
    `shaders/embed_transpose.comp`: one workgroup per (64-token tile, 32-element
    sub-block), each lane decoding one token's sub-block through
    `native_decode.glsl`'s `dqblk` and writing 32 f16 entries down `dst`'s
    column, so every store is coalesced across the 64 lanes. The full
    `embed_gather` format roster is built (`embed_transpose_f32`,
    `embed_transpose_f16`, … `embed_transpose_q6k`, …), read from the arena by
    device address (the STREAMED build only). `WeightLayout::token_embd` records
    the resident table's slot; `sc::device_session_start` gates the device path
    on the in-graph SC mode, dense (not sparse) SC, `gpu_embed` (table resident)
    and `Backend::embed_transpose(dtype, n_embd, vocab)`. On that path
    `canvas_inputs` does not materialize the host table and the denoise plan
    binds a per-plan `[cc]` i32 ids buffer to `tok_ids`. The CPU backend
    implements the op's reference (`dequant::sc_embt_from_bytes`, the host
    transpose through `bytes_to_f32`) and pins the shape through
    `GraphShape::embed_transpose` (and the oracle codec), so an emulated
    reference builds the same canvas graph; every other path keeps the host
    gather and the host transpose unchanged (the CPU's host SC, the sparse SC
    knob, multi-GPU wrappers). The canvas step's SC mode and one-time SC state
    (the ping pair, `sc_embT`, the sparse table, `prepare_denoise`) moved to
    `runner/denoise_sc.rs`, so `runner/denoise.rs` stays the step driver.
  - **Rounding is `float16_t(x)`'s, not `packHalf2x16`'s:** the first version
    cast with `packHalf2x16` and the recorder test caught it — RADV lowers
    `packHalf2x16` to the round-toward-zero pack instruction, which differed
    from `half::f16::from_f32` on 136 of 320 entries of a midpoint-heavy f32
    table (truncating every value below the midpoint, not only ties). The kernel
    now stores `float16_t(x)` (`OpFConvert`, round-to-nearest-even) and is
    bitwise the host build for f16 and f32 tables. The same `packHalf2x16`
    lowering is in `cast_half.comp`'s F16 build (`cast_f32_to_f16`), the only
    other f32→f16 pack site in the shader tree, unmeasured and untouched here:
    [radv-packhalf2x16-truncates](../backlog/radv-packhalf2x16-truncates.md).
  - **Measured**
    (`INFR_PROF_STAGES=1 infr bench --dev Vulkan0 unsloth/diffusiongemma-26B-A4B-it-GGUF -p 0 -n 128 -r 1`,
    ABBA ON/OFF/OFF/ON, where OFF is the same binary with `INFR_GPU_EMBED=0` —
    the host gather and the host `sc_embT` build, i.e. the pre-slice session
    start): the build line reads
    `built the SC soft-embedding weight (1476 MB) on device in 0.131 s` against
    `on host in 1.008/1.035 s`; the op profile puts the `embed_transpose_q6k`
    dispatch itself at 7.49 ms (1 dispatch), so the rest of the 0.131 s is
    pipeline creation, the 1.48 GB allocation and the wait. `setup` 0.35/0.35 s
    ON against 1.27/1.23 s OFF (−0.90 s: the host build's 1.01 s less the device
    build's 0.13 s, and the host f32 table's dequant happens in the OFF arm
    only). Gen128 reads 29.5/29.4 t/s ON against 29.7/29.7 t/s OFF and in-step
    parallel 2828.6/2825.4 against 2854.4/2854.3 t/s — 0.9% lower in both ON
    arms, which two runs an arm cannot call noise. Op profiles of the two arms
    put the steady step one dispatch apart (1299 ON against 1298 OFF: the
    prologue canvas `Op::EmbedGather`) with overlapping per-step device totals
    (88.0–90.0 ms ON against 86.0–89.2 ms OFF in their respective runs), so the
    ~0.8 ms/step is unexplained and sits inside the spread seen between steps of
    one run; no kernel inside the step changed, and the bench's `prepare` keeps
    the session start off the clock (`eeb294dba`, which the plan's +27.5% at
    `-r 1` predates).
    `infr run --dev Vulkan0 --temp 0 --seed 42 --max-new 64 "What is the capital of France?"`
    answers the same final sentence in both arms; the intermediate thought text
    differs, and the `INFR_PROF_DIFFUSION_TRACE` step-0 entropy is 0.486138 ON
    against 0.497460 OFF (both accept 147/256) — the OFF arm also moves the
    prompt prefill's embedding to the host table, and the device path's `dqblk`
    product order (`(d·sc)·(q−32)`) differs from the host dequant's
    (`(d·sc)·q + d·(−32·sc)`) in the last f32 bit, which the entropy-bound loop
    amplifies as the model doc describes. The real 26B
    `gpu_seam_matches_cpu_diffusion_gemma` and `_denoise` (GPU against the CPU
    oracle's logits) pass.
  - **Verified by:** `the_device_session_start_builds_sc_embt_bit_for_bit`
    (Vulkan0: for f16 and Q8_0 tables, the device-built `sc_embT` is bitwise the
    host build's, the host table is never materialized, and three transposed
    entries are checked individually);
    `embed_transpose_writes_the_transposed_f16_table` (`infr-vulkan`, Vulkan0:
    f16 and f32 tables bitwise the host transpose, the f32 one carrying exact
    f16 midpoints, Q6_K bitwise the GPU's `embed_gather` decode and the host
    dequant except the sign of exact zeros with a negative scale,
    `dsc·0 = −0.0`); the CPU reference
    `sc_embt_from_bytes_transposes_a_dense_and_a_quantized_table`;
    `an_emulated_canvas_step_writes_what_the_card_wrote_op_by_op` (321 outputs
    compared, `EmbedGather` worst 0); `gpu_seam_matches_cpu_diffusion_gemma` and
    `_denoise`; `gpu_seam_tolerance_synthetic_diffusion_gemma` and
    `_exp_sparse_sc` (refcache on). Gates: `cargo fmt --all -- --check`,
    workspace clippy (host and `aarch64-apple-darwin`), the three-crate and
    workspace rustdoc checks, `cargo nextest run -p infr-vulkan`,
    `-p infr-metal --test kernel_names`, `-p infr-core`, `-p infr-cpu`,
    `-p infr-llama --lib`, `cargo build --release --workspace`, the release
    `cpu_backend` suite (36 passed, 90 ignored) and the new precision table /
    token snapshot entries.
  - **Expected gain not seen on gen128:** the one-time saving is real in `setup`
    (−0.90 s measured) and the host RAM (~4.4 GB less: the 262144×2816 f32
    table, 2.95 GB, and the host f16 build buffer, 1.48 GB — arithmetic, not
    measured), but the bench clock no longer includes setup since `eeb294dba`,
    so no gain from this slice is expected in gen128 or the step time. What the
    measured runs show instead is the 0.9% in-step drift the **Measured** bullet
    records (0.7–1.0% lower gen128 in the same two ON arms), unexplained and
    with no step kernel changed.
  - **Portability:** Metal runs the same session start with its own kernels, S6
    of [metal-diffusion-gemma-perf](metal-diffusion-gemma-perf.md).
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
  the host build on the synthetic model (f16 and Q8_0 tables; the f16-midpoint
  rounding and the Q6_K decode are pinned by the recorder test, above);
  `gpu_seam_matches_cpu_diffusion_gemma*`; stage timing showing the build line —
  met on the card but not on the wall clock: the `embed_transpose_q6k` dispatch
  is 7.49 ms, while the build line the stage timing prints reads 0.131 s with
  the pipeline creation and the 1.48 GB allocation inside it (against 1.01 s on
  the host; see **Measured** above).
- **Portability:** the kernel is a plain dequant + transpose, backend-agnostic.
  Metal's port cut the weight build from 1.1 s to 0.11 s on an M3 Max (#224).

### S2 — One-read `dg_eb_sample`, folded into the step's submit

- **Status:** implemented 2026-12-31 on the RX 7900 XTX (RADV 26.3.3,
  `84be4fb54` plus this change, #224): `dg_eb_sample.comp` is a single coalesced
  pass over the `WG_X` contiguous chunks (256 on a device that admits a
  256-thread workgroup; each warp owns `P_SG` chunks, lanes stride a chunk by
  the subgroup width, online chunk `(max, sum_e, sum_ez)` and lowest-index
  argmax reduced across the subgroup), followed by a rescan of only the drawn
  chunk in index order. It also writes the row `max` and `Z` to new optional
  `Op::EbSample::dst_max`/`dst_z` outputs (Vulkan and the CPU reference).
  `Op::EbSample` is folded into the denoise graph (`build_graph`'s `eb_sample`):
  the separate `EbPlan` graph and submit are gone, and the
  draw/argmax/entropy/sampled (plus `max`/`Z`) buffers are allocated once per
  session (`SeamKv::eb_bufs`). Measured with
  `INFR_PROF_OPS=1 INFR_PROF_OP_SHAPES=1 ... -p 0 -n 128 -r 1`: `dg_eb_sample`
  293.7 ms over 50 dispatches (5.9 ms/call) → 30.0 ms over 50 (0.60 ms/call),
  gen128 27.1 → 28.3 t/s, in-step parallel 2604.9 → 2716.7 t/s, whole-run device
  total 4.78 → 4.62 s. Stage run (`INFR_PROF_STAGES=1`): steady `exec` 91.1 ms +
  `dl` 6.0 ms (97.1 ms) → `exec` 94.3 ms + `dl` 0.000 s (94.3 ms); the after run
  ran under heavy host I/O/CPU load and its forward ops were ~1–2% slower
  overall. The baseline `dl` was 6.0 ms, almost all of it the 5.8 ms shader, so
  the ~5.4 ms device+submit saving is the achievable part of the planned ~8 ms.
  Both `dg_eb_sample_matches_host_reference` (exact sampled ids, unchanged) and
  the new near-tie/chunk-boundary test pass. **Declined:** one-thread-per-chunk
  contiguous scanning for the one-pass loop measured 11.2 ms/step (2× the old
  three-pass kernel); details and measurements are in
  [`../kernel-tuning/device-memory-submit.md`](../kernel-tuning/device-memory-submit.md#diffusiongemma-sampler-reduction-layout).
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
- **Verified by (run 2026-12-31 on the RX 7900 XTX, RADV 26.3.3, `84be4fb54`
  plus this change):** `dg_eb_sample_matches_host_reference`,
  `dg_eb_sample_holds_near_ties_and_chunk_boundaries` and
  `dg_eb_sample_without_stats_matches_host_reference` pass on Vulkan0
  (`cargo nextest run -p infr-vulkan --locked --run-ignored all -E 'test(dg_eb_sample)'`);
  `eb_sample_parity` passes
  (`cargo nextest run -p infr-llama --locked --run-ignored all -E 'test(eb_sample_parity)'`:
  1 passed); `params_wave_parity`'s eb-sample wave32/wave64 case passes;
  `the_denoise_step_reduces_in_its_own_submit` and
  `a_backend_without_sampler_stats_gets_no_stats_outputs` pass on the CPU
  emulation; the DG gates `gpu_seam_tolerance_synthetic_diffusion_gemma`,
  `synthetic_diffusion_gemma_emulated_gate_and_refcache_query`,
  `gpu_seam_matches_cpu_diffusion_gemma` and
  `gpu_seam_matches_cpu_diffusion_gemma_denoise` pass; the full non-ignored
  `infr-vulkan` run passed 997 tests and the release `cpu_backend` suite passed
  36 (90 ignored). The Metal GPU tests for the port (`eb_sample_matches_cpu`,
  `dg_eb_sample_holds_near_ties_and_chunk_boundaries`,
  `eb_sample_writes_the_row_max_and_z_statistics`) are macOS-GPU-only
  (cross-clippy clean here, run on macOS CI).
- **Portability:** Metal's `dg_eb_sample` mirrors the Vulkan shader; the same
  rewrite applies with simdgroup reductions. Metal already pools `dev_dst`
  buffers (`dev_pool`, S4c), so only part of the per-step allocation cost
  applies there. The folded `Op::EbSample` already runs in Metal's denoise plan,
  and Metal's port of this slice landed in
  [metal-diffusion-gemma-perf.md](metal-diffusion-gemma-perf.md)'s S5
  (2027-01-01): `dg_eb_sample` is the one-read simdgroup kernel, writes
  `dst_max`/`dst_z`, and `MetalBackend::eb_sample_stats()` is `true`. Metal's
  plan still keeps the split `Op::Softmax` + `Op::Linear`, because
  `Backend::sc_softmax_linear` stays `false` (S4's Metal port is still open).

### S3 — `sc_embT` split-K tuning and an underflow-safe operand

- **Status:** measured and closed 2026-12-31 on the RX 7900 XTX (RADV 26.3.3,
  `eeb294dba`): no tuning or operand change landed. The split count is flat on
  the route RADV actually takes, and that route keeps the activations in f32, so
  there is no underflow to fix there. What is left is the wide-tile follow-up
  below.
- **What the route is:** `radv-rdna3-float-coopmat-off` sets
  `gemm.float_coopmat = false` on RDNA3 under RADV, so `float_linear` skips the
  coopmat split-K warptile the plan assumed (`native_gemm_warp_f16_sk`, 2
  splits) and `nc_gemm_choice` picks `NcGemm::FmaWide`:
  `native_gemm_fma_wide_f16_t64` (BM=128, BN=64, BK=32), 8 k-slices from
  `gemm_kq_fma.split_k_per_cu = 8` (88 tile workgroups × 8 k-slices = 704
  workgroups), with activations staged as **f32** (`shared vec4 As` in
  `native_gemm_fma.comp`; the f16 weight is unpacked to f32). Turning
  `gemm.float_coopmat = true` takes the GEMM to ~36 ms/step at 2 splits (~54 ms
  at 1 split): device total 4.77 → 5.34 s, gen128 19.6 → 18.7 t/s, so that row
  is right. The 4.77 s baseline, the sweep, the coopmat-on and the follow-up
  totals are the earlier runs' S0-profile numbers (S0: 4.76–4.78 s over 58,895
  dispatches), and their t/s rates use the S0 setup-included convention. A fresh
  profile on this tree (S0 re-measure, `eeb294dba`, setup excluded but the
  untimed `prepare` steps in the profile) gives device total 4.92 s over 62,017
  dispatches and `lin_vocab_in` 952.0 ms over 48 profile dispatches: the 47
  timed SC steps (step 0 has self-conditioning off) at 19.8 ms each plus the
  bench's untimed `prepare` SC step at 21.1 ms; gen128 26.2 t/s, in-step
  parallel 2514.6 t/s, setup 1.39 s.
- **Split-count sweep (FMA-wide route, `gemm_kq_fma.split_k_per_cu` = 0, 1, 2,
  4, 8, giving 1, 2, 4, 8 and 8 slices; earlier S0-profile runs, the 4.77 s
  baseline above):** the 1, 2, 4 and 8-slice arms gave whole-run device totals
  of 4.76, 4.81, 4.73 and 4.77/4.78 s (all ±1% of the 4.77 s baseline; the SC
  softmax + GEMM pair stayed 21.9–22.8 ms/step). The sweep is flat because the
  FMA-wide tile reads the weight once per BM=128 row tile (2×) and the f32
  activations once per BN column tile (44 at BN=64), and split-K divides k
  without changing either total. The coopmat window (`split_k.*`, 2 splits for
  this shape) was also swept through 4, 6 and 8 splits on other coopmat shapes:
  they change other dense GEMMs' routes (and the 2816×2048 shape regresses at
  8), not this one, so the window stays at 2.
- **Underflow-safe operand:** not a risk on this route: the probabilities stay
  f32 into `As` and the weight is already f16, so no activation cast to f16
  happens. Only the coopmat builds cast A to f16 (`native_gemm_warp.comp`
  `CMTYPE float16_t`), and that route is the slower one on this driver; a
  per-row power-of-two upscale would add dispatches to the FMA route for no
  precision gain. Metal's S4d f32 staging has no underflow question either.
- **Left open, a shape rule for the BN=128 wide tile:** the BN=128 wide tile on
  the same FMA route (`gemm_kq_fma.wide_fill_per_cu = 0`; at the default 1 the
  shape's 44 BN=128 workgroups against 96 CUs take BN=64) cut `lin_vocab_in`
  from 946.9 to 838.4 ms (20.1 → 17.8 ms per SC call, device total 4.77 → 4.66 s
  in the earlier S0-profile runs), because it halves the f32 A re-read;
  four-round ABBA means were 21.13 vs 20.85 t/s at gen128 and 2029.4 vs 1999.9
  t/s in-step parallel, ahead in 3 of 4 rounds (the same S0 setup-included rate
  convention). It is not landable as a device row: the same setting regresses
  the small-m F16/F32 prefill the adjacent `radv-rdna3-fma-wide-min-m` row
  covers (LFM3-1.7B-F16 pp64 2557 → 2439 t/s, −4.6%; gemma-4-E2B pp128 8578 →
  8338 t/s, −2.8%; ERNIE-4.5-0.3B-F16 pp64 8224 → 7684 t/s at a wide spread).
  The follow-up is a shape rule in `fma_wide_plan` (for example preferring
  BN=128 when `m` spans more than one BM=128 tile, where A traffic dominates),
  measured across DG and those small-m models.
- **Verified by (run 2026-12-31 on the RX 7900 XTX, RADV 26.3.3, `eeb294dba`
  plus this test/doc change):** the adapter test
  `diffusion_gemma_sc_embt_routes_to_the_fma_wide_tile_on_radv` beside
  `split_k_scaling_is_limited_to_the_measured_driver` in
  `adapter/adapter_tests/gemm_choice.rs` passes
  (`cargo nextest run -p infr-vulkan --locked -E 'test(diffusion_gemma_sc_embt)'`:
  1 passed; the full non-ignored `infr-vulkan` run: 995 passed) and pins the
  fixture's unmodified plan `(BN=64, 8 slices)`, `gemm.float_coopmat = false`,
  `nc_gemm_choice` → `NcGemm::FmaWide { bn: 64, splits: 8 }`, the coopmat plan's
  2 splits, the 1/2/4/8-slice mapping and the BN=128 tile.
  `gpu_seam_tolerance_synthetic_diffusion_gemma` and
  `synthetic_diffusion_gemma_emulated_gate_and_refcache_query` pass on Vulkan0
  (`cargo nextest run -p infr-llama --release --test gpu_tolerance --locked --run-ignored all`,
  `INFR_DEV=Vulkan0`, `INFR_TOL_REFCACHE=on`). The real 26B case
  `gpu_seam_tolerance_diffusion_gemma` does not pass on this card at
  `eeb294dba`: it failed its computed-bounds checks on `gpu` Int8 prompts 0–2
  and `gpu-float` prompts 0–1 — `mixed Linear data types` in every prefill and
  denoise (F16-operand dense warp kernels beside Int8/b32 MoE kernels; in
  `gpu-float`, F32 `native_gemm_fma_wide_f16_t64`/`native_idm_*` beside
  F16-operand kernels), `gpu` prompt 1 denoise `kl_max 3.7485e-1` over
  `2.1106e-1`, prompt 2 prefill a top-1 disagreement at position 172 (1.602 nats
  over the 1.50-nat margin), and routing misses over the `3.906e-3` / `1.953e-3`
  near ties — and was then stopped by the gate's 20-minute watchdog at 3524 s
  (2324 s of CPU-reference compute excused) while computing `gpu-float` prompt
  2's emulated references. This slice changes no kernel or routing, so that is
  the pre-existing RADV state; it is recorded in
  [`diffusion-tolerance-case`](../backlog/diffusion-tolerance-case.md), where
  the gate is not green on this card. The profile cannot show the split count:
  `lin_vocab_in`'s pending `label_next` wins over the shape label, and neither
  `kernel:m{m}:{k}x{n}` nor `splitk_reduce:m{m}:{k}x{n}` encodes the count, so
  the sweep used the whole-run device total, the SC softmax+GEMM pair and
  gen128.
- **Portability:** Metal already has this path (`linear_f16_cmm_ks`, S4d) and
  splits 8 ways for this shape (`f16_cmm_ksplit`, `MIN_K = 32768`, max 8); its
  f32 staging has no underflow question. The FMA-wide tile is Vulkan's
  non-coopmat tier only.

### S4 — Fused self-conditioning softmax and LM-head softcap

- **Status: landed (Vulkan; measured 2026-12-31 and 2027-01-01 on the RX 7900
  XTX, RADV Mesa 26.3.3, `e578d23e0` for the fused SC softmax and this tree for
  the softcap epilogue, #224).** The next step's self-conditioning softmax is
  now one `Op::SoftmaxLinear` (asked for by `Backend::sc_softmax_linear`): the
  dense in-graph SC plan reads the previous step's `Op::EbSample` row `max` and
  `Z` and applies `exp(x·t − m) / z` to the `sc_embT` GEMM's activation as it is
  loaded (`native_gemm_fma.comp` `-DWIDE -DFMT_F16 -DSC_SOFT`,
  `native_gemm_fma_wide_f16_t64_sc`, split-K ×8), so `softmax_dyn` and the 268
  MB `probs` buffer are gone from the step. **ABBA (ON/OFF/OFF/ON)** with two
  release binaries (`e578d23e0` and this tree;
  `INFR_PROF_OPS=1 INFR_PROF_OP_SHAPES=1 infr bench --dev Vulkan0 unsloth/diffusiongemma-26B-A4B-it-GGUF -p 0 -n 128 -r 1`):
  in-step parallel 2856.6/2853.1 vs 2805.2/2808.4 t/s (+1.7%), gen128 29.8/29.7
  vs 29.2/29.3 t/s, whole-run device total 4.38/4.38 vs 4.46/4.46 s (−1.8%, ~1.7
  ms/step), dispatches 68,115 vs 68,163. The op rows: off `lin_vocab_in` 20.2
  ms + `softmax_dyn` 1.9 ms a step (969.0 + 91.0 ms over 48 calls); on
  `native_gemm_fma_wide_f16_t64_sc` 21.7–21.8 ms a step (1.04–1.05 s over 48) —
  the fused GEMM costs ~1.5 ms/step more than the plain one (the exp recomputed
  on each of the 44 BN-tile re-reads of the activation) while removing the 1.9
  ms/step softmax pass, and the rest of the 1.7 ms/step saving is the 268 MB
  probability matrix no longer written and re-read (the other kernels run
  slightly faster on the smaller working set). Stage run (`INFR_PROF_STAGES=1`):
  gen128 29.8/29.8 vs 29.3/29.3 t/s, in-step parallel 2864.7/2862.5 vs
  2815.7/2812.7 t/s. **Accuracy:** on "What is the capital of France?"
  (`infr run --dev Vulkan0 --temp 0 --seed 42 --max-new 64`, 64 tokens) both
  builds answer "... the capital of France is Paris"; the diffusion trace
  (`INFR_PROF_DIFFUSION_TRACE=1`) has step 0 (no SC) identical (mean entropy
  0.526661, 144/256 accepted) and the first self-conditioned step within 0.2%
  (0.430920 vs 0.431923, both 176/256 accepted); later steps diverge as the
  entropy-bound loop amplifies a one-ulp change (the documented behaviour — a
  later intermediate sentence differs, the answer does not). Verified by
  `matmul_fma_wide_sc_matches_cpu` (Vulkan0: direct and split-K against an f64
  CPU reference within 1e-4), `the_fused_softmax_gemm_lowers_and_matches_cpu`
  (the lowering through the adapter: the `_sc` tile and its `splitk_reduce`
  recorded, the padded-dst copy, the output against an f64 reference),
  `softmax_linear_matches_softmax_then_linear` and
  `softmax_linear_reads_the_first_rows_of_an_oversized_weight` (CPU),
  `a_bad_softmax_linear_geometry_is_refused` (`check_softmax_linear`),
  `the_fused_self_conditioning_softmax_answers_as_the_split_pair` and
  `the_fused_self_conditioning_softmax_refuses_mismatched_statistics` (CPU
  emulated ping graph: 9.2e-5 against the split pair's 3.5e-4 bound),
  `the_fused_softmax_gemm_plans_the_sc_embt_tile_on_radv`, the `op_hashes` case
  and the precision-token snapshot. The synthetic DG tolerance gate and
  `an_emulated_canvas_step_writes_what_the_card_wrote_op_by_op` drive denoise
  with `u: None` (no reducer, no statistics), so they build the split
  `Op::Softmax` + `Op::Linear` graph and do not exercise the fused op. **Softcap
  epilogue (second half, 2027-01-01):** the LM-head softcap
  (`cap · tanh(x / cap)`, cap = 30) now folds into the warp tile's `-DSOFTCAP`
  epilogue. A `softcap` pattern in `crates/infr-core/src/fusion.rs`
  (`Linear(dst) → Softcap(x = dst, dst = dst)`, the hatch
  `kernels.vulkan.fuse_softcap` / `INFR_FUSE_SOFTCAP`, on by default) plans the
  fold, and the Vulkan adapter lowers it to the
  `native_gemm_warp_*_n128_ag_softcap` builds (the plain BM=64 A_GLOBAL n128
  tile and its `_fa`/`_srow` twins) where the route is that tile; every other
  route records the pair split, so a device or dtype without the epilogue stays
  correct. **ABBA (`INFR_FUSE_SOFTCAP=0|1`, OFF/ON/ON/OFF, one release binary —
  it predated the final-tree Q2_0/PQ2_0 predicate exclusion, which leaves the
  measured Q6_K route and its shader unchanged)**
  (`INFR_PROF_OPS=1 INFR_PROF_OP_SHAPES=1 infr bench --dev Vulkan0 unsloth/diffusiongemma-26B-A4B-it-GGUF -p 0 -n 128 -r 1`):
  in-step parallel 2837.1/2824.2 vs 2844.2/2842.0 t/s, gen128 29.6/29.4 vs
  29.6/29.6 t/s, whole-run device total 4.42/4.45 vs 4.41/4.41 s, dispatches
  68,166 vs 68,116 (−50). The op rows: off `native_gemm_warp_q6k_n128_ag`
  361.3/364.5 ms over 50 calls (7.2–7.3 ms) + `softcap` 26.6/26.6 ms over 53
  calls (502.0/501.3 µs); on `native_gemm_warp_q6k_n128_ag_softcap` 371.1/371.9
  ms over 50 calls (7.4 ms) + `softcap` 158.2/41.8 µs over the 3 remaining
  prefill calls — the epilogue adds ~0.15–0.2 ms/step to the GEMM and removes
  the 0.55 ms/step standalone pass. Verified by
  `a_softcapped_linear_folds_its_softcap_into_the_warp_epilogue` (Vulkan0: the
  folded graph dispatches `store_f16` + `native_gemm_warp_q8_0_n128_ag_softcap`
  only, and its output is within 1e-5 of the split pair (relative to
  max(|value|, 1)) and within the f16-operand bound of an f64 reference;
  `INFR_FUSE_SOFTCAP=0` dispatches the split pair),
  `a_softcapped_lm_head_denoise_step_folds_to_the_epilogue_on_the_card`
  (synthetic DG with `final_logit_softcapping = 30`, a 32-row canvas and a Q8_0
  tied embedding: the step takes `native_gemm_warp_q8_0_n128_ag_softcap` with no
  standalone `softcap`, and its logits are within 1e-6 relative of the fold-off
  step), `a_softcapped_lm_head_emits_the_in_place_softcap_pair` (CPU: the graph
  shape), `softcap_folds_an_in_place_pair_and_rejects_unsafe_shapes` and
  `softcap_hatch_comes_from_the_config` (core fusion), the Feed attribution case
  `an_in_place_fused_softcap_output_is_the_last_writers_with_the_units_bound`,
  and the precision-token snapshot. The synthetic DG tolerance gate
  (`gpu_seam_tolerance_synthetic_diffusion_gemma`, whose model has no
  `final_logit_softcapping`) and the op-by-op canvas test still drive their
  softcap-free fixtures (`u: None`), so they do not exercise the fold; the real
  26B Q4_K_M `gpu_seam_tolerance_diffusion_gemma`
  (`final_logit_softcapping = 30`) does, and is the pre-existing RADV failure
  recorded in
  [`diffusion-tolerance-case`](../backlog/diffusion-tolerance-case.md). The new
  synthetic DG cases above do. **Portability:** the op is backend-agnostic
  (`Op::SoftmaxLinear`, `check_softmax_linear`); the CPU executes the reference,
  Vulkan lowers it to the wide FMA tile only where its route for the shape is
  that tile (a coopmat device or another shape keeps the split pair — the runner
  asks `Backend::sc_softmax_linear(rows, vocab, ne)`), and Metal refuses the op
  in `check_supported_graph` and keeps the split pair. The `softcap` core
  pattern is backend-agnostic too, and Metal keeps the split op; both Metal
  ports are open ("Left, on Metal" below). The statistics belong to the step
  whose logits the ping slot holds: any step that writes no statistics (no
  reducer, or a backend without the stats outputs) clears them, so a fused step
  whose previous step did not reduce, whose previous step reduced at another
  sampler temperature, or that is handed supplied or seeded logits (a
  full-length `Kept` seed after a reset or a failed step, which the fused path
  has no host-side fallback for — such a block restarts from a
  self-conditioning-off step) is refused with a message naming the statistics.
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
  no `softmax_dyn` dispatches and no `softcap` dispatch on the 48 denoise steps
  (the 3 remaining calls are prefill rows the warp epilogue does not cover).
- **Portability:** backend-agnostic graph change (a fused op or an epilogue flag
  on `Op::Linear`); Vulkan folds the `softcap` where its warp-tile epilogue
  build exists and Metal keeps the split op.
- **Left, on Metal:**
  - **The fused self-conditioning softmax.** `MetalBackend::sc_softmax_linear`
    is `false` and `check_supported_graph` refuses `Op::SoftmaxLinear`, so the
    denoise plan keeps the split `Op::Softmax` + `Op::Linear`, and the row
    `max`/`Z` its `dg_eb_sample` writes wait unused in `EbBufs`
    ([metal-diffusion-gemma-perf](metal-diffusion-gemma-perf.md) S5). The port
    is a `-DSC_SOFT` arm of its coopmat f16 GEMM that applies `exp(x·t − m) / z`
    while loading the activation.
  - **The LM-head softcap epilogue.** `linear_f16_cmm_ks` takes the same
    in-place epilogue. The core pass already plans the fold
    (`FusionCfg::softcap`, `crates/infr-core/src/fusion.rs`) and Metal passes
    `softcap: None`; the fused GEMM would apply `cap · tanh(y / cap)` where the
    standalone `softcap` runs today, which stays correct meanwhile.

### S5 — MoE at ~16 rows per expert, with the Q8 quantize hoisted

- **Status: landed (measured 2026-12-31 on the RX 7900 XTX, RADV Mesa 26.3.3,
  `ad02918cf`, #224; paged-arm hoist landed 2027-01-02).** Both parts in one
  change. **Hoisted quantize:** the resident batched MoE arm quantizes each of
  the `rows` rows once (`quant_q8`) and gathers them into the packed slot layout
  by `bucket_rows` (`gather_rows`) instead of `quant_q8_gather` per
  `(row, expert)` pair — bit-identical, as a row's Q8 codes do not depend on
  which expert reads it; `quant_q8_gather` 123.4 ms (2.57 ms/step) became
  `quant_q8` 18.9 ms + `gather_rows` 19.5 ms = 38.4 ms (0.80 ms/step), gen128
  26.2 → 26.7 t/s, device total 4.91 → 4.85 s. **Paged-arm hoist (landed
  2027-01-02):** the paged batched int8 arm (`paged_moe/batched.rs`) quantizes
  each of the `rows` rows once into `moe_pgb_q*_row` and gathers them into the
  packed slots through the resident arm's shared `QuantRowGather`
  (`gather_rows_rounded`), replacing the fused `quant_q8_gather`. The 24 GB card
  keeps DiffusionGemma Q4_K_M's expert banks resident by default, so the paged
  arm needs a paged placement: `INFR_CACHE=8g` paged 30/30 expert layers (3821
  blocks, 7.52 GB budget). ABBA before/after/after/before on DiffusionGemma
  Q4_K_M, RX 7900 XTX RADV, `INFR_CACHE=8g`, `-p 0 -n 16 -r 1`,
  `INFR_PROF_OPS=1 INFR_PROF_OP_SHAPES=1`: `quant_q8_gather` 240.9/247.5 ms
  (1500 calls, 2.89/2.92% of device) became `quant_q8` 35.9/36.4 ms +
  `gather_rows` 32.5/32.2 ms = 68.4/68.6 ms (0.82/0.81%), device total 8.35/8.47
  → 8.34/8.29 s; the paged end-to-end `gen` stayed 0.2 t/s (serving the expert
  blocks dominates it, so the hoist shows only in the device report). Pinned by
  `paged_batched_ffn_hoists_q8_quantize_and_matches_host` (one `quant_q8` +
  three `gather_rows` dispatches, no `quant_q8_gather`, host-reference output)
  and `paged_batched_ffn_fuses_act_q8`. **16-row expert tile:**
  `native_gemm_i8cm_q4k_xp16` / `_q6k_xp16` (`TILE_BT=16`, one 16-row coopmat
  fragment per subgroup) behind `moe_mmq.bm16_max_avg_rows` and the
  `radv-rdna3-moe-xp16` table row; ABBA ON/OFF/OFF/ON
  (`INFR_TUNE_DISABLE= radv-rdna3-moe-xp16`,
  `INFR_PROF_OPS=1 INFR_PROF_OP_SHAPES=1 infr bench --dev Vulkan0 unsloth/diffusiongemma-26B-A4B-it-GGUF -p 0 -n 128 -r 1`):
  `expert_gateup` 847.0/849.6 against 910.3/911.7 ms (17.65 against 18.97 ms per
  timed step, −6.9%), gen128 27.2/27.1 against 26.9/26.9 t/s, device total
  4.78/4.80 against 4.83/4.84 s. **Declined (measured):** the mmq `Q5_0`/`Q8_0`
  down `BM=16` tile (regressed 19% / 16% — at a mean of 16 rows about 45% of
  experts hold 17–32, so one weight re-read per row tile costs more than the
  compute it saves) and `BT=16, BW=128, BKS=4` (635.6 against 564.7 µs at
  `BW=64`). **Expected gain not met:** the ~12 ms/step did not happen — the two
  measured parts came to −1.8 ms/step and −1.3 ms/step. **Down `Q5_0`/`Q8_0`
  int8 coopmat tier (landed 2027-01-01):** `native_gemm_i8cm_q5_0_xp` / `_xp32`
  and `native_gemm_i8cm_q8_0_xp` / `_xp32` behind `moe.coopmat_q5_0_q8_0` and
  the `radv-rdna3-moe-coopmat-legacy` row; DiffusionGemma Q4_K_M on the RX 7900
  XTX RADV, ABBA ON/OFF/OFF/ON
  (`INFR_TUNE_DISABLE=radv-rdna3-moe-coopmat-legacy`): `expert_down` 506.0/507.8
  against 552.1/552.2 ms over the 48 timed steps (10.54/10.58 against
  11.50/11.50 ms per step, −8.3%; `Q5_0` −4.8%, `Q8_0` −12.6% a call), gen128
  29.8/29.8 against 29.4/29.5 t/s, in-step parallel 2864.2/2860.2 against
  2823.9/2830.3 t/s, device total 4.39/4.40 against 4.45/4.44 s. The
  `moe_mmq.bm32_max_avg_rows` crossover re-measure closed 2027-01-01 on both
  `Vulkan0` and `Vulkan1` with the default kept at 24. The quantize and
  down-tier numbers and the parameters live in
  [`kernel-tuning/moe.md`](../kernel-tuning/moe.md).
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

- **Status: partial (measured 2026-12-31 on the RX 7900 XTX, RADV Mesa 26.3.3,
  `c60dc0682` + this change, #224).** Both named levers were measured at
  `m = 256` and declined; one build landed: the **Q5_0 A_GLOBAL warp family**
  (`native_gemm_warp_q5_0_ag` / `_n128_ag` / `_sk_ag`, behind the
  `radv-rdna3-dense-q5-0-ag` row, `gemm_warp.q5_0_ag`). DiffusionGemma's 16 Q5_0
  dense FFN-down calls a step plus its Q5_0 self-conditioning down (fused
  residual) — 17 calls at `m = 256`, `k = 2112`, `n = 2816` — ran the staged
  narrow tile (`native_gemm_warp_q5_0_n128` / `_n128_res`, f32 A in LDS): 197.6
  µs average a call → 72.1 µs `_sk_ag` + 5.8 µs `splitk_reduce`, 3.36 → 1.33
  ms/step, **-2.0 ms/step**; steady op-profile dense q/k/v/o+FFN rows 18.89 →
  17.01 ms/step. **ABBA (ON/OFF/OFF/ON)** with
  `INFR_TUNE_DISABLE=radv-rdna3-dense-q5-0-ag`: ops runs in-step parallel
  2606.1/2596.4 vs 2570.7/2561.6 t/s, gen128 27.1/27.0 vs 26.8/26.7 t/s,
  whole-run device total 4.76/4.76 vs 4.81/4.81 s; stage runs 2626.2/2618.1 vs
  2597.8/2584.1 t/s, gen128 27.4/27.3 vs 27.1/26.9 t/s, steady step `exec` 92
  ms + `dl` 6 ms (setup 1.48 s). **Measuring the named levers**
  (`gemm_bench dense_m256_projection_bench`, 9 shapes across
  `N = 2048/2816/4096/4224/8192`; table in
  [`kernel-tuning/gemm.md`](../kernel-tuning/gemm.md), "Dense projections at
  `m = 256`"): the **BM=128** warptile built for Q4_K/Q5_K/Q6_K/Q8_0 A_GLOBAL
  and Q5_0 staged was bitwise equal to BM=64, yet slower on 7 of 9 shapes
  (`q4k_kv` 161.5 → 234.8 µs, `q8_0_ffn_down` 56.5 → 142.4, `q4k_o_full` 206.1 →
  339.1; only `q4k_q_swa` 161.5 → 155.9 and `q4k_ffn_gate_up` 148.7 → 144.0
  ahead by 3%), so no build is kept. The **int8 coopmat route**
  (`gemm_i8cm_kq.enabled=true`) quantized activations (~1 ms/step of
  `quant_q8`/`gelu_mul_fused_q8` replacing `store_f16`) and lost on the
  Q4_K/Q8_0 split-K shapes; end to end gen128 26.5 vs 27.0 t/s, in-step 2540.0
  vs 2587.3 t/s — declined, no RADV row. **Expected gain not met:** 18.2 → ~9 ms
  did not happen; the dense tiles remain dequant-bound (18–53 TF direct), and
  and this is left: the 6.5 ms f16 floor is still 2.6x away, and the in-shader
  dequant is the limit. Untried: a separate dequant-once weight pass per shape,
  or a larger N tile with fewer accumulator fragments per warp. The direct
  A_GLOBAL tiles reach 18–53 TF at these shapes (36–60 TF on the wide ones); the
  2027-01-01 `dqblk` load-packing moved Q5_0 (`q5_0_ffn_down` 76.5 → 63.9 µs a
  call) and not the Q4_K and Q6_K shapes. The k-aware split-K gate landed
  2027-01-01 (`radv-rdna3-split-k-depth`, `split_k.min_k_per_split` 1152): the
  shallow 88-workgroup `k = 2112` shapes take the direct A_GLOBAL tile, DG
  gen128 29.9 vs 30.2 t/s (+1.0%) on the 2027-01-01 ABBA (see
  [`kernel-tuning/gemm.md`](../kernel-tuning/gemm.md)).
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

- **Status: landed (measured 2026-12-31 on the RX 7900 XTX, RADV Mesa 26.3.3,
  `b9de01157` + this change, #224).** Two changes landed and the two named
  levers were measured and declined; the ~3.5 ms/step target was not met. The
  **workgroup-grid swizzle** in `native_gemm_warp.comp` (`tile_coords`) walks
  the M tiles of one N column consecutively in groups of four, so the four
  64-row tiles of `m = 256` stream each weight column through one L2 window (the
  LM head's 605 MB weight is fetched from DRAM once instead of four times; the
  map is a bijection over the tile grid, so outputs are unchanged). The **direct
  output write** in `padded_dst_direct` lets an `Output` whose rows are a whole
  64-row pad — the 256-row `sc_ping` slot — be written by the GEMM directly
  instead of through the pooled padded temp plus `copy_buffer`, leaving the f32
  logits written once (one 268 MB copy a step gone). **Measuring the named
  levers** (`gemm_bench dense_m256_projection_bench`, now with the four LM-head
  rows; table in [`kernel-tuning/gemm.md`](../kernel-tuning/gemm.md), "Dense
  projections at `m = 256`"): the **wide BN=256 tile**
  (`INFR_TUNE=gemm_warp.wide_tile=true`, `native_gemm_warp_q6k_ag`, BK=32) is
  slower on every LM-head row (`q6k_lm_head` 2816×262144 8122 → 10381 µs,
  `k = 4096` 10034 → 16024, `q4k_lm_head` 5509 → 6908, `n24576` 717 → 830,
  `q4k_q_full` 246 → 585), so no row sets it. The **int8 coopmat Q6_K route**
  (`gemm_i8cm_kq.enabled=true`) runs the LM head as `native_gemm_i8cm_q6k_l` at
  8.25 ms/step against 7.34 ms for the f16 warp tile, and its activation
  quantize adds 1.21 ms/step (`quant_q8` 121 calls 13.1 µs vs 0.38 ms/step);
  whole-run gen128 27.9 vs 28.9 t/s, in-step parallel 2677.0 vs 2770.9 t/s,
  device total 4.67 vs 4.52 s (final binary: 28.4 vs 29.4 t/s, 4.62 vs 4.45 s) —
  declined, no row. **ABBA (OFF/ON/ON/OFF,
  `infr bench --dev Vulkan0 ... -p 0 -n 128 -r 1` with
  `INFR_PROF_OPS=1 INFR_PROF_OP_SHAPES=1`):** gen128 28.5/28.5 vs 29.4/29.3 t/s,
  in-step parallel 2737.2/2736.4 vs 2820.3/2817.3 t/s, whole-run device total
  4.54/4.53 vs 4.45/4.46 s, dispatches 68,213 → 68,163; the LM head op 7.6/7.7
  vs 7.3/7.3 ms a call, the 571/568 µs `copy_buffer` gone, `softcap` 576/577 →
  500/509 µs. **Expected gain not met:** 7.6 → ~4 ms did not happen; the LM head
  stays dequant-bound at 54 TF (`q4k_lm_head` reaches 81 TF on the same shape),
  left open: ~7.3 ms against its 3.1 ms f16 floor, dequant-bound like S6's
  tiles, whose untried directions apply here too.
- **Code (original plan):** `m256 2816→262144` Q6_K takes the f16 warp tile at
  7.6 ms. Try the int8 coopmat Q6_K route and a wider N tile; keep the f32
  output written once into `sc_ping`. As in S6, int8 cannot raise the ceiling
  (both WMMA peaks are ~123 TOPS, floor 3.1 ms), so the int8 route is worth
  measuring for its cheaper dequant and operand traffic; the wider N tile is the
  main lever.
- **Expected gain:** 7.6 → ~4 ms: ~3.5 ms/step (measured: −1.7 ms/step).
- **Risk:** as S6.
- **Verified by:** `gemm_bench` LM-head rows (measurements);
  `padded_dst_direct_needs_the_padded_rows_in_the_buffer` and
  `a_whole_pad_output_records_no_copy` (the direct Output write, the latter
  counting the recorder's copy dispatches at 256 vs 250 rows);
  `native_gemm_warp_iq4nl_matches_cpu` (m = 70 and 300: the swizzle's two-tile
  and five-tile grids, the latter with a one-tile tail group);
  `iq2_s_and_iq3_s_warp_gemm_matches_host`,
  `warp_q5_0_ag_matches_the_staged_tile_and_host`; the DG synthetic tolerance
  gate (`gpu_seam_tolerance_synthetic_diffusion_gemma`).
- **Portability:** the M-major grid order ports to Metal's `cmm` tile choice
  (grid ordering is backend code); the direct output write is backend-agnostic;
  the int8 route has no Metal equivalent.

### S8 — Canvas attention tiles

- **Status: partial (measured 2026-12-31 on the RX 7900 XTX, RADV Mesa 26.3.3,
  #224).** One tiled build landed: `attn_nc_fa_bidir_hd512_r32`
  (`-DBIDIR -DROWS32`, BM=32 instead of 16, one staged K/V stream over 32 canvas
  rows, bit-identical to the base tile) behind `attn_nc_fa.canvas_tile` and the
  `radv-rdna3-canvas-attn-tile` row. The hd=256 sliding-window layers' 64-row
  tile (`attn_nc_fa_bidir_hd256_r64`) was built, measured and **declined**: it
  loses at every depth. Stock shape (`-p 0 -n 128`, kv 257 = 1 prompt + 256
  canvas, the baseline table's kv 264 has the same five 64-key blocks): the 5
  hd512 calls a step moved 325.2/325.5 → 300.3/302.6 µs a call (81.3/81.4 →
  75.1/75.7 ms per 250 calls), 1.63 → 1.51 ms/step, **−0.12 ms/step**; at depth
  (`-d 768`, kv 1025) 1091 → 971.5/972.3 µs a call, 5.45 → 4.86 ms/step, **−0.59
  ms/step**; the 25 hd256 calls are unchanged (154.4/154.7 → 153.6/155.5 µs each
  at kv 257, 492.5/492.8 → 491.7/493.7 µs at kv 1025) because they keep the base
  tile. **ABBA (ON/OFF/OFF/ON)** with
  `INFR_TUNE=attn_nc_fa.canvas_tile=true|false`
  (`INFR_PROF_OPS=1 INFR_PROF_OP_SHAPES=1 infr bench --dev Vulkan0 unsloth/diffusiongemma-26B-A4B-it-GGUF -p 0 -n 128 -r 1`,
  and with `-d 768`): gen128 28.6/28.7 vs 28.7/28.7 t/s at kv 257 and 29.9/29.7
  vs 29.7/29.7 t/s at kv 1025, in-step parallel 2750.1/2753.3 vs 2758.3/2755.9
  t/s and 2574.5/2555.8 vs 2552.5/2551.1 t/s, whole-run device total 4.52/4.55
  vs 4.54/4.54 s and 4.69/4.68 vs 4.71/4.71 s (the per-step delta is inside the
  run-to-run noise; the per-op report's 250-call totals above are the signal).
  **Isolated kernel bench** (`attention_prefill_nc_fa_bidir_bench`, one dispatch
  per submit, recorder segment GPU time): the card's clocks are bimodal on an
  idle run (a long hd512 cell reads 0.31 ms at boost and 0.63 ms at the low
  state), so only the kv 264 cell resolves: `_r32` 0.591/0.591 vs base
  0.598/0.629 ms, matching the DG profile's −7% a call. **Expected gain not
  met:** 5.4 → ~2 ms did not happen — the 25 hd256 calls are 3.9 of the 5.5
  ms/step and a 64-row tile has no room to help there (its grid drops to 64
  workgroups on the 96-CU card, +0.75 ms/step in the DG profile: 155.6 → 185.8
  µs a call); what landed is the hd512 tile's −0.12 ms/step at kv 257 and −0.59
  ms/step at kv 1025. A 48-row hd256 tile would give 96 workgroups but needs
  ~37.6 KB shared memory (past the 32 KB guarantee) and 256 rows do not divide
  by 48; unmeasured. A shared-target-dir stale artifact bit once during this
  slice — the release test binary linked an `_r32` SPIR-V compiled from the
  pre-slice shader (ROWS32 unknown there → BM=16, half the canvas rows never
  written, a bogus 1.75× in the isolated bench); every release out dir now holds
  the current SPIR-V (sha256 `46b13591ba94…`, 72196 bytes) and the numbers above
  come from that verified build.
- **Code:** the canvas mask gives every row the same `[lo, P+C)` range, so a
  query tile of 16–64 canvas rows can share one K/V stream. Tune
  `attn_nc_fa_bidir_hd256`/`_hd512` for this shape (rows 256, kv 264 here,
  growing by 256 per committed block).
- **Expected gain:** 5.4 → ~2 ms at P = 8: ~3 ms/step, more at depth.
- **Risk:** low (sum order within a row's softmax).
- **Verified by:** attention parity tests for the canvas mask at kv 264, 1,024
  and 4,096; profile. Run 2026-12-31:
  `attention_prefill_nc_fa_bidir_tiled_is_bit_identical` (bit-identical to the
  base tile over partial tiles, `lo` offsets and kv 264..4096),
  `attention_prefill_nc_fa_bidir_tile_takes_the_canvas_gate`,
  `diffusion_gemma_canvas_attention_vulkan_parity` (base and tiled within 1.4e-6
  of the CPU reference at kv 264/1024/4096, base-vs-tiled 0).
- **Portability:** Metal did the same for hd512 (S4b `q4` tile) and gates it on
  `kv_len ≥ CANVAS_HD512_Q4_MIN_KV_LEN` (512), where it regressed at short
  context; at kv 264 Metal takes the 8-way split kernel
  (`attention_canvas_hd512_f16kv`) instead, which argues for gating the tiled
  kernel on kv length here too and sharing the kv-length choice. Measured on
  Vulkan: the doubled-row f16 tile does not regress at short context (it wins at
  kv 257 in the DG profile and at kv 264 in the isolated kernel bench), so no kv
  gate was added — `attn_nc_fa.canvas_tile` is a plain switch and the
  `radv-rdna3-canvas-attn-tile` row turns it on where it was measured; other
  devices keep the base tile. Metal keeps its own kv gate until its tile is
  measured.

### S9 — A device-resident step loop

- **Status: implemented experimental, off by default (measured 2026-12-31 on the
  RX 7900 XTX, RADV Mesa 26.3.3, #224), behind `kernels.exp_device_step_loop`
  (`INFR_EXP_DEVICE_STEP_LOOP`); no tuning-table row selects it.** The
  acceptance, the renoise choice, the canvas update and the stop test run in one
  256-thread workgroup (`dg_canvas_step.comp` behind `Backend::canvas_step`,
  asked for by `Backend::device_canvas_step(rows)` — Vulkan where the device has
  `shaderFloat64`), and the step loop enqueues step `s + 1` before the host
  reads step `s`'s stop flag, discarding the speculative step on a stop. It is
  **not on by default**: the measured net is ~0 on a full-schedule bench and
  negative on a block that stops early.
  - **What was added.** `infr_core::eb_step` is the step's reference — the
    `total_cmp` entropy order with ties by position, `accept_by_entropy_bound`'s
    f64 sum in the host's own `(cum + e) - e <= bound` sequence, the f32 mean
    entropy in index order and the stability/confidence stop — and its
    `canvas_step` is what the host loop (`denoise_block`) now runs (the two host
    helpers moved there). The CPU backend's `canvas_step` runs that reference
    over the bound buffers, so an emulated session executes the device loop's
    buffers. Vulkan runs `dg_canvas_step.comp`: one workgroup, a bitonic sort of
    the `(total_cmp key, position)` pairs in shared memory (padding last),
    thread 0 the sequential f64 bound scan, then the renoise/canvas/accept
    writes across the rows. `SeamKv::eb_bufs` gained ping-pong pairs (`argmax`,
    `accepted`, `state`, `canvas` ids) and the per-step `renoise` upload; the
    denoise forward binds `tok_ids` to `canvas[step % 2]` and dispatches
    `Backend::canvas_step` after the forward (its own submit, 0.03 ms), and the
    host reads only the step's state words and argmax canvas. On a stop or an
    abort between steps the loop discards the speculative step exactly as the
    host loop's own order does — the completed step's stop is honoured before
    the abort latch is polled, so a stop and an abort at the same boundary are
    the host's natural stop — restoring the generator snapshot (`Rng::restore`),
    the ping slot and the sampler statistics, and returning the state of the
    executed steps only (`DeviceBlockResult::rng_state`), which `denoise_block`
    restores into the caller's generator. `device_step_loop` gates all of it —
    the knob, the device session start and dense SC,
    `Backend::device_canvas_step` — so Metal, a Vulkan device without f64, the
    multi-GPU wrappers and the emulated host arm keep the host loop.
  - **RADV's f64 NaN comparison:** the kernel's ordered compare answered true
    for a NaN entropy, accepting the row the reference rejects
    (`dg_canvas_step_matches_the_reference` caught it). The kernel now tests the
    f32 inputs for NaN/inf and a NaN/`-inf`/`+inf` bound, the host's ordered
    semantics; recorded in [`known-issues.md`](../known-issues.md) ("RADV
    accepts a NaN in an ordered double comparison").
  - **Measured — full-schedule bench**
    (`INFR_PROF_OPS=1 INFR_PROF_OP_SHAPES=1 INFR_PROF_STAGES=1 infr bench --dev Vulkan0 unsloth/diffusiongemma-26B-A4B-it-GGUF -p 0 -n 128 -r 1`,
    ABBA ON/OFF/OFF/ON, ON a build of this tree with the device loop active and
    OFF the same tree with `device_step_loop` forced off — both built before the
    knob made the default off; `INFR_EXP_DEVICE_STEP_LOOP=1` re-arms the same
    loop in the shipped binary, checked by the 48 `dg_canvas_step` dispatches
    appearing in its op profile): gen128 29.2 t/s in all four arms, in-step
    parallel 2803.4/2801.7 ON against 2799.0/2800.3 OFF, whole-run device total
    4.47/4.47 against 4.48/4.48 s, dispatches 68,214 against 68,166 (48
    `dg_canvas_step`, one per step, 0.03 ms a call), steady wall per step
    91.85/91.86 against 91.95/91.90 ms, whole-step device time 88.90/89.16
    against 89.29/89.21 ms (the wall-minus-device gap ~2.7–2.9 ms/step in both
    arms), `dl` 0.000 s in every arm (the device loop's own state/argmax
    readback is outside `denoise_forward`'s `dl`; see
    [`device-memory-submit`](../kernel-tuning/device-memory-submit.md)). This
    block runs the full 48-step schedule, so it wastes no speculative step: what
    the kernel removes (a 256-row sort and three mapped readbacks, ~0.1 ms/step)
    about equals the extra submit.
  - **Measured — a block that stops early**
    (`infr run --dev Vulkan0 --temp 0 --seed 42 --max-new 64 unsloth/diffusiongemma-26B-A4B-it-GGUF "What is the capital of France?"`,
    `INFR_PROF_STAGES=1`, ABBA): OFF 7 steps (sum of the steps' `exec`
    0.641/0.642 s, decode 54 tok @ 65.7/65.7 tok/s), ON 8 steps (0.727/0.729 s,
    59.5/59.3 tok/s) and the same answer — the arm means 65.7 → 59.4 tok/s,
    −9.6%. The discarded speculative step is 1/7 of that block; the real model's
    blocks are ~7 steps, not the ~48 the plan's ~1/48 estimate assumed, which is
    why the knob ships off.
  - **Verified by:** `dg_canvas_step_matches_the_reference` (Vulkan0: 1 to 256
    rows, ties, a NaN, a negative fp-noise entropy, negative zero, bounds on the
    sorted prefix sums),
    `dg_canvas_step_holds_the_host_ordered_comparison_on_nan_and_inf`,
    `dg_canvas_step_compares_the_whole_previous_argmax`;
    `the_device_step_loop_matches_the_host_loop_step_for_step` (CPU emulation,
    knob on: device against host over two blocks — every step's argmax canvas
    and accepted mask, the tokens, steps and blocks — for a full schedule, a
    stop at step 0, a mid-block stop at step 5 with `stability_threshold` 2, an
    abort after step 0 (a poll-counting latch, so the polls themselves are
    compared), and a stop at step 0 with the latch tripping at the next step's
    boundary — that case is red under the old ordering, checked; knob off leaves
    the state slots untouched);
    `the_device_step_loop_returns_the_generator_state_of_the_executed_steps`
    (fails without `Rng::restore`, checked);
    `restoring_a_snapshot_discards_the_speculative_steps_draws`;
    `the_vulkan_device_step_loop_matches_the_host_loop_step_for_step` (Vulkan0,
    ignored: the same five cases on the card);
    `exp_device_step_loop_is_off_by_default_and_read_from_the_environment`;
    `diffusion_tests` and the `eb_step` reference tests; and the precision-token
    snapshot (`precision_tokens/sample.snap` gained the `dg_canvas_step` stem).
  - **Portability:** the loop's plumbing and `infr_core::eb_step` are
    backend-agnostic; the f64 bound is not, so Metal has no `device_canvas_step`
    and keeps the host loop — as does the default Vulkan path while the knob is
    off. No Metal port is planned while the loop stays opt-in and measured
    ~0/negative.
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

- **Status:** implemented experimental (2026-12-31), behind
  `kernels.exp_sparse_sc` (`INFR_EXP_SPARSE_SC`), off by default; no
  tuning-table row selects it.
- **Code:** `Op::ExpSparseSoft` replaces the dense full-vocab `Op::Softmax` +
  `sc_embT` `Op::Linear` GEMM of the in-graph self-conditioning: one workgroup
  per canvas row keeps the row's top-`EXP_SPARSE_SC_K` (64) logits, computes
  their probabilities under the full-row softmax and the dropped mass, and
  gathers those embedding rows from a row-major f16 copy of `token_embd`
  (`SeamKv::sc_sparse_emb`) to sum `soft = Σ p_k · E_k`. The host CPU path
  (`diffusion_self_cond`) takes the same sparse branch; the CPU backend runs the
  reference arithmetic (`infr_core::sparse_sc`); Vulkan runs
  `exp_sparse_sc.comp`; Metal runs the host fallback. Each step with the knob on
  logs `dropped_max` and `bound = dropped_max · max embedding-row L2 norm`
  (`6.5335` on this file).
- **Measured (RX 7900 XTX, RADV, `unsloth/diffusiongemma-26B-A4B-it-GGUF`
  `Q4_K_M`, `infr bench --dev Vulkan0 <model> -p 0 -n 128 -r 1`, 1 rep):**
  - knob off: device total `4.54 s`, `gen128: 28.6 t/s`, `48.0 steps`, in-step
    parallel `2744.8 t/s`, setup `1.61 s`; the replaced rows are `lin_vocab_in`
    `985.4 ms` / 48 calls (`20.5 ms/step`) and `softmax_dyn` `91.1 ms`
    (`1.9 ms/step`).
  - knob on: device total `3.53 s`, `gen128: 36.6 t/s`, in-step parallel
    `3514.5 t/s`, setup `0.73 s`; `exp_sparse_sc` `95.4 ms` / 48 calls
    (`2.0 ms/step`). −1.01 s device total, −21.0 ms/step: the whole win is the
    GEMM plus softmax it replaces.
  - stage run (`infr run --dev Vulkan0 --temp 0 --seed 42 --max-new 64`, "What
    is the capital of France?", `INFR_PROF_STAGES=1`): knob off 54 tokens @
    `28.4 tok/s`, per-step total `0.093–0.122 s`; knob on `48.7 tok/s`, per-step
    total `0.072–0.075 s`, the same tokens as the dense run and the oracle text.
- **Accuracy (the bound is real):** on that prompt's 6 self-conditioned steps
  the per-step bound is `0.001271–0.188325` (dropped mass `0.000195–0.028824`)
  and the output is identical to the dense path. The bench's random canvases are
  high-entropy on every row: over its 48 steps the bound reaches `2.436969`
  (dropped mass up to `0.372995`), so the knob must stay off until the owner
  accepts the accuracy loss. The synthetic gate passes with the knob on
  (`gpu_seam_tolerance_synthetic_diffusion_gemma_exp_sparse_sc`, shadow PASS on
  Vulkan0); the real 26B `gpu_seam_tolerance_diffusion_gemma` still fails on
  RADV for pre-existing reasons
  ([backlog](../backlog/diffusion-tolerance-case.md)).
- **Verified by:** `the_sparse_soft_embed_stays_within_the_reported_bound`,
  `exp_sparse_soft_matches_its_definition_on_the_cpu`, `exp_sparse_sc_parity`
  (Vulkan), `a_bad_exp_sparse_soft_geometry_is_refused`, the `op_hashes` case,
  `exp_sparse_sc_is_off_by_default_and_read_from_the_environment`,
  `the_sparse_self_conditioning_knob_selects_the_exp_plan_only_when_on`,
  `the_sparse_self_conditioning_knob_builds_the_row_major_table_and_runs`,
  `gpu_seam_tolerance_synthetic_diffusion_gemma_exp_sparse_sc`.
- **Judge the dropped mass on real chat prompts.** The bench figures above come
  from a one-token prompt that took all 48 steps, so they show a worst case. S3
  of [real-text-benches](real-text-benches.md) reruns the knob on real chat
  prompts.
- **Waiting on the owner:** whether that accuracy loss is acceptable, with the
  options, is under [Waiting on the owner](#waiting-on-the-owner).
- **Left:** a Metal MSL kernel. Metal runs the host reference fallback today,
  correct and slow, untested on an Apple GPU (the M3 Max runs on `#224` had the
  knob off). It reads the f16 table through `weight_buf`, which decodes it to a
  cached f32 copy (~2.9 GB for the 26B model), so the working-set guard trips on
  a Mac.
- **Note on the synthetic gate:** the synthetic DG fixture has
  `VOCAB = 64 == EXP_SPARSE_SC_K`, so the knob-on gate keeps every probability
  (`dropped == 0`) and checks the wiring, graph shape and kernel parity only,
  not the dropped-mass regime; the real-model bounds above are the accuracy
  evidence.
- **Portability:** backend-agnostic graph change (`Op::ExpSparseSoft`).

## Ranked by expected gain

S3 closed at no gain (measured, see S3), so it is not listed.

| Slice | Gain per step                                                                                                                                                                                                                                |
| ----- | -------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| S5    | ~12 ms                                                                                                                                                                                                                                       |
| S6    | ~2 ms measured (Q5_0 A_GLOBAL; BM=128 and int8 declined)                                                                                                                                                                                     |
| S2    | ~5.4 ms measured (0.60 ms shader, folded into the step submit)                                                                                                                                                                               |
| S10   | ~20 ms measured (experimental, off by default)                                                                                                                                                                                               |
| S7    | ~1.7 ms measured (grid swizzle + direct `sc_ping` write; wide tile and int8 declined)                                                                                                                                                        |
| S8    | ~0.1 ms measured at kv 257, ~0.6 ms at kv 1025 (hd512 `_r32`; hd256 64-row tile declined)                                                                                                                                                    |
| S4    | ~1.7 ms measured (SC softmax fused into the GEMM; LM-head softcap epilogue open, ~0.55 ms/step left)                                                                                                                                         |
| S9    | ~0 measured on the full-schedule bench (in-step parallel +0.1%, device total −0.01 s); −9.6% decode on a ~7-step block that stops early (one discarded speculative step); experimental, off by default behind `kernels.exp_device_step_loop` |
| S1    | −0.90 s per session (setup 1.27/1.23 → 0.35/0.35 s; build 1.01 → 0.13 s wall, 7.5 ms on the card), ~4.4 GB less host RAM; gen128 and the step time: no gain expected since `eeb294dba` (measured 0.9% in-step drift, unexplained; see S1)    |
