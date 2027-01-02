# Mixture-of-Experts (MoE) kernels

Vulkan tuning parameters for Mixture-of-Experts routing thresholds, expert
GEMMs, cooperative-matrix expert tiles, cooperative vector dispatch, paged
decode handoff, and expert MMQ tile geometry (`moe.*`, `moe_mmq.*`). See
[`../kernel-tuning.md`](../kernel-tuning.md) for resolution levels, CLI
inspection, and overrides.

## Expert routing path and small-batch threshold

### `moe.small_m`

- **Type / default:** `0..=64`, default `8`.

Largest batch (`m`) that takes the small-batch MoE path (per-row id-GEMVs);
larger batches take the batched expert GEMM. Capped at `64`: past that one
dispatch can outlast the GPU hang watchdog.

The seam caps a MoE model's prefill chunk at `MOE_SMALL_M_CHUNK_MAX_ROWS` when
the small-m path is what a chunk past that height would run: no batched expert
GEMM covers the model — the packed int8 arm off or unavailable
(`Backend::moe_experts_int8`), and the batched fp32 K-quant arm not serving its
routed banks either (`Backend::moe_experts_kq_fma`, asked per routed layer) — or
its expert widths fail `moe_expert_gemm_widths_ok`. A device that takes the
batched fp32 K-quant arm therefore keeps the full chunk even without an
accelerated int8 dot; `moe.small_m` at the cap's own height leaves the batched
arm nothing taller to take, so it keeps the cap.

### `moe.int8_experts`

- **Type / default:** `bool`, default `true`.

Turns on the routed experts' batched and paged int8 expert GEMMs
(`matmul_mmq_experts` and `matmul_mmq_experts_paged`) past `moe.small_m`, and
also gates the small-batch id-GEMV (`native_mmv_id_multi`), resident and paged,
for `rows > 1` on the formats `small_m_int8_dtype_ok` lists (decode `rows == 1`
stays on the f32 id-GEMV), on a device with an accelerated int8 dot. Off, every
MoE prefill keeps the small-batch f32 expert path at any row count unless the
batched fp32 K-quant expert GEMM (`gemm.kq_fma`) covers the model.
`native_mmv_id_multi`'s output rows per workgroup is fixed at
`NATIVE_MMV_IDM_NR = 2` (not a tuning parameter). The seam reads
`moe.int8_experts` through `Backend::moe_experts_int8` and holds a model's
prefill chunk at `MOE_SMALL_M_CHUNK_MAX_ROWS` — the rows the small-batch f32
expert path was measured at, past which a full chunk through it can hang the GPU
— only where no batched expert GEMM covers the model: the packed int8 arm off or
unavailable, and the batched fp32 K-quant arm (`Backend::moe_experts_kq_fma`)
not serving its routed layers either. `moe_mmq.*` only picks a tile inside the
batched arms.

**Expert GEMM tile alignment and work-splitter tagging.** The batched `MoeFfn`
arms' expert GEMMs (`Recorder::matmul_mmq_experts` and
`matmul_mmq_experts_paged`, every `native_gemm_mmq_*` `EXPERT_GRID` build) cover
`n` in whole `MOE_EXPERT_GEMM_TILE_N` tiles (`tilesN = n / BN` in the shaders,
`expert_grid_x` on the host). A width `n_ff_exp` that is not a multiple of the
tile width (such as `32` or `96` in synthetic fixtures) is routed to the small-m
id-GEMV arm (`infr_core::tensor::moe_expert_gemm_widths_ok`, read by both
adapter arms); `expert_grid_x_or_refuse` refuses it by name, and placement caps
such a model's Vulkan prefill chunk at `MOE_SMALL_M_CHUNK_MAX_ROWS`
(`moe_small_m_chunk_cap`, read by `ubatch_rows`). Additionally,
`linear_native_id_multi`, `linear_native_id_multi_at`, and
`linear_native_id_multi_paged` tag `work_next` when `rows > 1`
(`gpu_seam_work_split_moe_id_multi`), so small-m MoE chunks obey the
work-bounded submit splitter instead of relying only on
`MOE_SMALL_M_CHUNK_MAX_ROWS`.

- **Declined:** per-load `min()` and per-store tail-tile guards in the 17
  `EXPERT_GRID` `native_gemm_mmq_*.comp` shaders. No known shipped MoE model has
  unaligned `n_ff_exp`, and the host width gate (`moe_expert_gemm_widths_ok` ->
  `linear_native_id_multi`) keeps aligned MoE shapes free of inner-loop shader
  overhead while matching the f64 host reference to `<= 1.02e-6` of RMS on
  `Vulkan0` (`moe_batched_ffn_widths`).

**Batched MoE activation quantize.** The int8 batched arms (resident and paged)
quantize each input row to Q8 once (`quant_q8` over `rows` rows, into per-token
code/scale/remainder buffers) and gather those rows into the packed slot layout
by `bucket_rows` through `gather_rows` (`gather_rows_rounded` for the shared
copy) — one copy each for the int8 codes, the f16 scales and the int16 code
sums, and the resident arm adds a fourth for the outlier remainders under its
outlier quantizer (`quant_q8_with` with `qha_row`); the paged arm stays at three
— instead of quantizing every `(row, expert)` assignment in one
`quant_q8_gather` pass. A row's Q8 codes do not depend on which expert reads it,
so the packed rows are bit-identical to the per-slot quantize. Measured on
DiffusionGemma Q4_K_M (RX 7900 XTX RADV, `-p 0 -n 128 -r 1`, 2026-12-31, the
16-row tile row disabled; totals over the run's 48 timed steps, divided by 48
for the per-step figures): `quant_q8_gather` 123.4 ms (2.57 ms/step) became
`quant_q8` 18.9 ms + `gather_rows` 19.5 ms = 38.4 ms (0.80 ms/step), gen128 26.2
-> 26.7 t/s, device total 4.91 -> 4.85 s.

The **paged batched arm** (`paged_moe/batched.rs`) took the same hoist on
2027-01-02. The 24 GB card keeps DiffusionGemma Q4_K_M's expert banks resident
by default, so the paged arm is reached with a paged placement: `INFR_CACHE=8g`
paged 30/30 expert layers (3821 blocks, 7.52 GB budget). ABBA
before/after/after/before on DiffusionGemma Q4_K_M (RX 7900 XTX RADV,
`INFR_CACHE=8g`, `-p 0 -n 16 -r 1`, `INFR_PROF_OPS=1 INFR_PROF_OP_SHAPES=1`):
`quant_q8_gather` 240.9/247.5 ms (1500 calls, 2.89/2.92% of device) became
`quant_q8` 35.9/36.4 ms + `gather_rows` 32.5/32.2 ms = 68.4/68.6 ms
(0.82/0.81%), device total 8.35/8.47 -> 8.34/8.29 s; the paged end-to-end `gen`
stayed 0.2 t/s (serving the expert blocks dominates it). Pinned by
`paged_batched_ffn_hoists_q8_quantize_and_matches_host` (one `quant_q8` + three
`gather_rows` dispatches, no `quant_q8_gather`, host-reference output) and
`paged_batched_ffn_fuses_act_q8`.

## Cooperative-matrix batched expert GEMMs

### `moe.coopmat_experts`

- **Type / default:** `bool`, default `false` (on for discrete AMD RDNA3 under
  Mesa RADV via `radv-rdna3-moe-coopmat-experts`).

Opt-in int8 cooperative-matrix `EXPERT_GRID` batched MoE expert GEMM
(`native_gemm_i8cm_*_xp` / `_xp32`, and `native_gemm_i8cm_cm2_*_xp` / `_xp32`
when `VK_NV_cooperative_matrix2` is active) for `Q4_K` and `Q6_K`, when the
device enumerates int8 cooperative matrices, passes the accumulator-layout
probe, and the stage dimensions meet the kernel alignment (`k % 256 == 0` and
`n % 64 == 0`). Taking this tier bypasses `quant_q8.experts_hi` for that stage
and uses plain Q8 activation quantization. Disabled under
`linear.lineup = float`.

### `moe.coopmat_mxfp4`

- **Type / default:** `bool`, default `false`.

Opt-in int8 cooperative-matrix `EXPERT_GRID` batched MoE expert GEMM
(`native_gemm_i8cm_mxfp4_xp` / `_xp32`) for `MXFP4`, split from
`moe.coopmat_experts` because `MXFP4` (`gpt-oss-20b` `-10.08%`) regresses on RX
7900 XTX RADV against the scalar `dp4a` MMQ tile (`native_gemm_mmq_mxfp4_xp`)
where `Q4_K`/`Q6_K` gain (`Qwen3.6-35B-A3B` `+6.75%` `pp512@d0` / `+4.88%`
`pp2048@d0`). Requires int8 cooperative matrices, the accumulator-layout probe,
and `k % 64 == 0 && n % 64 == 0`. Disabled under `linear.lineup = float`.

Measured on `gpt-oss-20b` `MXFP4` (RX 7900 XTX RADV, 2026-12-30, ABBA under
`gatr perf`, off against on): `pp512@d0` 5,217.5 against 4,691.6 t/s,
`pp4096@d16384` 3,377.7 against 3,236.5 (−4.18%), `tg64@d0` flat (one row stays
at or below `moe.small_m`). Per dispatch the tile is about 15% slower in both
stages: gate/up 1,039.2 against 1,193.2 µs, down 1,065.9 against 1,229.1 µs. The
`Q4_K` gate/up tile of `Qwen3.6-35B-A3B` is 18.8% faster at `pp512` (454.8
against 369.3 µs) and 9.7% at `pp2048`. Greedy output was identical for 64
tokens on both models.

### `moe.coopmat_q5_0_q8_0`

- **Type / default:** `bool`, default `false` (on for discrete AMD RDNA3 under
  Mesa RADV via `radv-rdna3-moe-coopmat-legacy`).

Opt-in int8 cooperative-matrix `EXPERT_GRID` batched MoE expert GEMM
(`native_gemm_i8cm_q5_0_xp` / `_xp32` and `native_gemm_i8cm_q8_0_xp` / `_xp32`)
for `Q5_0` and `Q8_0`, split from `moe.coopmat_experts` so the `Q5_0`/`Q8_0`
tier is measured and enabled apart from the K-quant one. Requires int8
cooperative matrices, the accumulator-layout probe, and
`k % 64 == 0 && n % 64 == 0`; neither format has a 16-row (`_xp16`) tile.
Disabled under `linear.lineup = float`. The parameter covers both stages of a
model whose gate/up banks are `Q5_0`/`Q8_0`; only the down stage was measured,
so gate/up is unmeasured.

Measured on DiffusionGemma Q4_K_M (RX 7900 XTX RADV, 2027-01-01, ABBA
ON/OFF/OFF/ON, `INFR_TUNE_DISABLE=radv-rdna3-moe-coopmat-legacy`,
`INFR_PROF_OPS=1 INFR_PROF_OP_SHAPES=1 infr bench --dev Vulkan0 unsloth/diffusiongemma-26B-A4B-it-GGUF -p 0 -n 128 -r 1`):
`expert_down` total 506.0/507.8 ms against 552.1/552.2 ms over the run's 48
timed steps (10.54/10.58 against 11.50/11.50 ms per step, −8.3%), of which
`Q5_0` 286.3/287.9 ms over 800 dispatches (357.9/359.9 µs each) against
300.7/300.9 ms (375.9/376.1 µs, −4.8%) and `Q8_0` 219.7/219.9 ms over 700
(313.9/314.2 µs each) against 251.4/251.3 ms (359.2/359.0 µs, −12.6%); gen128
29.8/29.8 against 29.4/29.5 t/s, in-step parallel 2864.2/2860.2 against
2823.9/2830.3 t/s, device total 4.39/4.40 against 4.45/4.44 s. At `k = 704` the
GEMM has only 11 `BKS=2` iterations, so the coopmat path's fixed staging cost is
a larger share than in gate_up; the down-shape micro-bench
(`gemm_bench moe_expert_down_i8cm_bench`, `k = 704`, `n = 2816`, 128 experts,
2048 pairs, balanced counts) reads `Q5_0` 749.9 against 765.2 µs `dp4a` and
`Q8_0` 630.0 against 720.8 µs.

## Cooperative vector and paged decode handoff

### `moe.coopvec`

- **Type / default:** `bool`, default `false`.

Opt-in `VK_NV_cooperative_vector` MoE expert GEMV over an F16 expert bank
(`native_idm_f16_coopvec`, built from `native_gemv_id_f16_coopvec.comp`,
`M = 16, K = 32`), for MoE decode and the small-batch MoE path (`moe.small_m`)
alike, in place of the float `native_idm_f16` build. Gated on
`caps.f16 && caps.coopvec_f16_f32`, `in_f % 32 == 0 && out_f % 16 == 0`, and a
64-byte aligned arena base and per-expert byte stride; anything else keeps
`native_idm_f16`. As with `gemv.coopvec` ([`gemv.md`](gemv.md)), a block of
activations past 32768 is scaled by a power of two before it is rounded to f16.
`Q8_0` and `Q4_K` banks have builds of their own (`native_idm_coopvec_*`), which
need the INT8 combination and have no parity test. Unvalidated on hardware
(compile-checked and `spirv-val`-validated; `moe_f16_coopvec_gemv_matches_host`
is the parity test).

**Caveats before reading a result of `moe.coopvec`:** each invocation points
`coopVecMatMulNV` at its own 16-row matrix tile with `RowMajor` layout, not one
shared matrix in `InferencingOptimal` layout (which needs a
`vkConvertCooperativeVectorMatrixNV` repack at load), so measure that layout too
before concluding coopvec does not pay. `probe_coopvec_combos` and the
`caps.coopvec_f16_f32` gate have only run their extension-absent path. Not
covered: other quantized expert banks, the paged pager arena and the single-slot
`linear_native_id`. RADV does not list `VK_NV_cooperative_vector` (Mesa 26.1.4
in default and driconf modes; Mesa 26.3.3 on the RX 7900 XTX and Raphael,
`vulkaninfo`), so AMD under RADV cannot run it.

### `moe.paged_decode_handoff`

- **Type / default:** `bool`, default `false`.

Opt-in GPU-resident paged-MoE decode handoff. A small-m paged layer whose
unrouted experts are not all resident records `moe_paged_hit` over the router's
routed ids and the layer's frozen LUT tape window, then gates its paged id-GEMVs
through `linear_native_id_multi_paged_indirect`: a full hit skips the
synchronous router-id readback (`sync_stream` and the download), while any miss
zeroes the GEMV workgroups, rolls the forward's written KV rows and recurrent
state back from a snapshot, and reruns the synchronous `execute_static` path.
Only graphs whose persistent state is dense F16/F32/BF16 or block-aligned planar
`Q8_0` `WriteKv` rows plus whole-buffer recurrent state are eligible; a low-bit
quantized KV cache or another writer declines the handoff. Unvalidated on
hardware; parity tests
`paged_moe_decode_handoff_full_hit_and_forced_miss_match_execute_static` and
`paged_moe_decode_handoff_q8_0_kv_full_hit_and_forced_miss_match_execute_static`.

## Batched expert MMQ tile geometry

`moe_mmq.bm32_max_avg_rows`, `moe_mmq.bm16_max_avg_rows`,
`moe_mmq.wide_bn_max_k`, and `moe_mmq.wide_bn_small_tile` control tile selection
for batched MoE expert GEMMs (`native_gemm_mmq_*_xp*` and the int8 coopmat
`native_gemm_i8cm_*_xp*`):

### `moe_mmq.bm32_max_avg_rows`

- **Type / default:** `0..=256`, default `24`.

Max average rows per active expert (`rows * n_used / n_expert`) selecting
`BM=32` over `BM=64` (`0` disables `BM=32` on both the mmq and the int8 coopmat
expert GEMM routes). The small tile's fixed cost per workgroup is spread over
less work. The default of `24` came in with real model runs (`b3285b53`,
2026-07-08, RX 7900 XTX, 3 interleaved reps): Qwen3.6-MoE, at about 16 rows per
expert, went from 2714 to 2840 t/s at pp512 (llama.cpp 2979.5), and
Qwen3-30B-A3B, at about 32, stayed within noise, its tile unchanged (both arms
ran `BM=64`). On the mmq family the dead-row mask (`be6365348`, 2026-07-13)
measured `BM=32` a loss on Qwen3-30B-A3B pp512: 3054 t/s at `BM=64` against 2584
at `BM=32` `BN=64` and 2881 at `BM=32` `BN=128`, that commit concluding from the
kernel's structure that shrinking `BM` is the wrong fix. It timed no Qwen3.6-MoE
run, so the 16-row case is what the benches below re-open.

- **Measured 2027-01-01** with `moe_expert_row_tile_bench_real_skew`,
  `moe_expert_row_tile_bench`, `moe_expert_row_tile_bench_down` and
  `moe_expert_grid_bound_bench`
  (`INFR_MEASURE=1 cargo nextest run -p infr-vulkan --release --locked --test gemm_bench --run-ignored all --no-capture -E 'test(moe_expert_)'`;
  two runs per card; load average 8.8 to 11.5 while they ran under `gatr perf`;
  the two sweeps pass `INFR_TUNE=moe_mmq.bm32_max_avg_rows=256` so their
  routing-default arm is `BM=32` against the high-average probe's `BM=64`).
  `Vulkan0` is the RX 7900 XTX under RADV, `Vulkan1` the 2-CU Raphael iGPU. The
  cards disagree, and the benches exercise the mmq family only:
  - **RX 7900 XTX, mmq: `BM=32` loses.** On the real routing distributions
    (`COUNTS_30B`, `COUNTS_36MOE`), `gate_up` `Q4_K` took 1206/1266 us against
    856/866 us at ~32 rows (qwen3-30B-A3B) and 1101/1066 us against 857/836 us
    at ~16 (qwen3.6-MoE), 27 to 46% slower; `down` took 496/491 us against
    550/544 us (`Q6_K`, ~32 rows) and 394/403 us against 399/408 us (`Q5_K`, ~16
    rows), 1 to 10% faster. The balanced `gate_up` sweep (~16 to ~256 rows) was
    slower at every shape, 2 to 45%, and so was the `down` `Q5_K` sweep (~16 to
    ~128 rows), 2 to 54% (with a wide run-to-run spread at ~64 rows). With
    `moe_mmq.wide_bn_small_tile=false` the `gate_up` arms still lost (1193/1596
    us against 820/1116 us at ~16; 1264/1442 against 869/908 at ~32), consistent
    with the second row tile re-staging the weight bank: the toggle only rules
    out the wide-N build, and the weight re-staging is the kernel's own account
    of why the small tile loses.
  - **Raphael iGPU, mmq: `BM=32` wins.** On its 8-expert shapes, `BM=32` against
    `BM=64`: in the `Q6_K`-down case, skewed (8 rows per expert on average,
    hottest expert 32), `gate_up` `Q4_K` 141/142 us against 249/255 us and
    `down` `Q6_K` 99/100 against 158/161; in the `Q5_K`-down case `gate_up`
    `Q4_K` 141/144 against 250/252 and `down` `Q5_K` 93/93 against 111/113 —
    `gate_up` is `Q4_K` in both, the bench's label naming the down bank. The
    `BM=32` arm is the probe `rows * n_used / n_expert` = 32 * 1 / 8 = 4.
    Balanced at ~8 rows `gate_up` 144/144 against 298/295 and `down` 91/92
    against 113/114; balanced at ~33 rows `gate_up` 299/299 against 342/343 and
    `down` 184/185 against 173/174 (net ~6% for `BM=32`, gate/up carrying twice
    the down stage's FLOPs). ~33 rows is the one measured point past the default
    and no real model was timed on this part
    ([`raphael-igpu-moe-bm32-row`](../backlog/raphael-igpu-moe-bm32-row.md)).
  - **`moe_expert_grid_bound_bench` varies only the grid bound, never the
    tile.** It fixes the routing — the production 128-expert shape at `n_used` 8
    on the XTX, the 8-expert shape at `n_used` 2 on the iGPU — and moves the
    bound over 64 to 256 (32 to 96), so `rows * n_used / n_expert` follows the
    bound at bound / 16 (bound / 4) = 4 to 16 (8 to 24), under the default 24
    throughout. Every cell therefore runs `BM=32`, and the bench says nothing
    about a 32/64-row crossover. What it sizes is the grid: on the RX 7900 XTX
    `gate_up` balanced falls from 1727/1674 us at bound 64 to 969/976 us at
    bound 256 and `down` sits at 406 to 453 us over bounds 64 to 256 (bounds 64
    and 128 are skipped in the skewed case, whose hottest expert holds 150
    rows); on the iGPU it is flat, 136 to 148 us `gate_up` and 76 to 84 us
    `down` over bounds 32 to 96.
  - **Kept at 24, no table row.** On the RX 7900 XTX the `Q4_K`/`Q6_K` expert
    GEMMs run the int8 coopmat `EXPERT_GRID` tier wherever the int8 gate admits
    the stage (the `moe.coopmat_experts` snapshot row
    `radv-rdna3-moe-coopmat-experts`, with `k` a multiple of 256 and `n` of 64),
    and that tier reads this same parameter (`matmul_i8cm_kq_experts`), so a row
    lowering it there would move the tier from `BM=32` to `BM=64` at ~17 to 24
    rows, unmeasured by these mmq benches
    ([`moe-i8cm-bm32-tile-unmeasured`](../backlog/moe-i8cm-bm32-tile-unmeasured.md)).
    A stage that misses the gate falls back to `matmul_mmq_experts_with`, whose
    `BM=32` selection at ≤24 rows pays the mmq loss measured above;
    Qwen3.6-MoE's `Q5_K` down is always on mmq, since the int8 coopmat builds
    cover `Q5_0` and `Q8_0` and not `Q5_K`, and it measured 1% faster with
    `BM=32` above. The mmq `BM=32` tile still pays on the iGPU, and no other
    device was measured.

- **Tried and declined:** a separate, higher threshold for the gate/up stage
  than for the down stage. An end-to-end interleaved `infr bench` pp512 A/B with
  the split threshold wired in showed no measurable difference (about 3040 t/s
  either way), with Qwen3-30B-A3B and Qwen3.6-MoE (`81378a0b`, 2026-07-08); the
  record names neither the device nor the model of the figure.
- Down-stage against gate/up compute rate at production counts, profiled on a
  DiffusionGemma Q4_K_M run on `Vulkan0` (2026-07-06, `8e01cb1e`): about 8.1
  against 10.2 TFLOPS.

### `moe_mmq.bm16_max_avg_rows`

- **Type / default:** `0..=256`, default `0` (`16` on discrete AMD RDNA3 under
  Mesa RADV via `radv-rdna3-moe-xp16`).

Max average rows per active expert selecting the 16-row tile over the BM=32/64
ones (`0` disables it). Only the batched MoE expert GEMMs that carry a 16-row
build take it: the int8 coopmat `Q4_K`/`Q6_K` `EXPERT_GRID` GEMM
(`native_gemm_i8cm_q4k_xp16` / `native_gemm_i8cm_q6k_xp16` — `TILE_BT=16`, one
16-row coopmat fragment per subgroup; the `Q5_0`/`Q8_0` int8 coopmat builds have
none; `BT=16, BW=128, BKS=4` was tried and lost, 635.6 us against 564.7 us at
`BW=64`), and no mmq build: the `Q5_0`/`Q8_0` `BM=16` down tile was measured on
DiffusionGemma and regressed 19% / 16% (BM=16 re-reads an expert's weights once
per row tile, and at a mean of 16 rows about 45% of experts hold 17–32).

Measured with `radv-rdna3-moe-xp16` on RX 7900 XTX RADV (2026-12-31, ABBA
ON/OFF/OFF/ON, `INFR_TUNE_DISABLE=radv-rdna3-moe-xp16`, DiffusionGemma Q4_K_M
`-p 0 -n 128 -r 1`): `expert_gateup` 1500 dispatches over the run (the 48 timed
steps plus the untimed prepare/prefill) 847.0/849.6 ms, 564.7/566.4 us each,
against 910.3/911.7 ms, 606.8/607.8 us each, on the 32-token tile — 17.65
against 18.97 ms per timed step (total / 48), -6.9%; gen128 27.2/27.1 against
26.9/26.9 t/s, device total 4.78/4.80 against 4.83/4.84 s. At 16 rows per expert
the tile only pays because its compute drops faster than the extra weight
traffic costs; both expert GEMMs stage and compute serially, so the kernel time
is close to memory + compute.

### `moe_mmq.wide_bn_max_k`

- **Type / default:** `0..=65536`, default `1024`.

Max input width `k` for the `BM=64` batched MoE expert tile to take the wide
`BN=128` kernel (`_xp128`) on `Q4_K`/`Q6_K` (`0` disables `BM=64` wide-N).

### `moe_mmq.wide_bn_small_tile`

- **Type / default:** `bool`, default `true`.

Whether the `BM=32` batched MoE expert tile is eligible for the wide `BN=128`
kernel (`_xp32w`) on `Q4_K`/`Q6_K`. Measured with `50059c9a` (2026-07-11,
interleaved, 3 reps; the record names no device): pp512 went from 2413–2467 to
2588–2612 t/s on Ornith-1.0-35B `Q4_K_M` and from 2957–2962 to 3084–3096 on
Qwen3.6-35B-A3B `Q4_K_M`.

## Related parameters in other areas

- [`mmv_mw.moe_float`](gemv.md#mmv_mwmoe_float): holds one-row Linears on graphs
  with routed experts on the dequantizing float GEMVs (default `true`, accuracy
  first).
- [`gemv_id_sg.*`](gemv.md#subgroup-decode-gemvs-gemv_sg-gemv_id_sg): subgroup
  expert (id-indexed) decode GEMV parameters (`enabled`, `rows`, `min_out`,
  `max_out`) for `Q6_K`/`Q5_K`/`IQ3_S`.
- [`quant_q8.experts_hi`](gemv.md#quant_q8blocks_per_wg-and-quant_q8experts_hi):
  outlier quantizer (`quant_q8.comp -DHI`) for the routed experts' batched
  `Q4_K`/`Q6_K` GEMMs.
