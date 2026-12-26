# Retire bit-for-bit GPU tests

**Status:** planned 2026-12-27; starts after v0.11.0, with S1. Inventory read at
`3e83831f2`; nothing was run.

The owner's rule (2026-12-27): a GPU test that demands exact equality goes as
soon as a tolerance test covers the same builds and shapes. That is a per-kernel
case scored against its emulation or an f64 reference with a computed bound, or
a model case on the emulated gate. Until then the test stays. A test whose
exactness does not depend on a driver's rounding stays for good.

The rule, and what counts as covered, is in [`AGENTS.md`](../../AGENTS.md),
"Tests".

## Counts

| Crate                   | A: retire | B: needs a case first | C: keep | D: decide | Total   |
| ----------------------- | --------- | --------------------- | ------- | --------- | ------- |
| `infr-vulkan`           | 11        | 82                    | 148     | 11        | 252     |
| `infr-llama`            | 1         | 34                    | 54      | 8         | 97      |
| **Vulkan total**        | **12**    | **116**               | **202** | **19**    | **349** |
| `infr-metal` (separate) | 0         | 0                     | 17      | 7         | 24      |

Of the 12 in A, one may go as it stands.

A model gate judged by measured rows does not count: its bound is not computed.

A test is counted once, by the claim that matters most; a second claim is named
beside it. Part claims inside a C or B test (a CPU comparison next to a replay
comparison) are listed under "Halves that wait" in B10.

## The table names builds that no case runs

Read this before trusting `case: Some(…)` in `precision_table/table.rs`. These
stems carry a case name, but the case never dispatches them (found by looking
for each cased stem in the harness sources, then reading the case structs:
`LinearRun` and `Int8Case` have no residual field):

- `int8_mmv`: every `_res`, `_o4_res` and `_m16_res` build of Q4_0, Q4_K, Q6_K
  and Q8_0, the packed-metadata twins included;
- `int8_mmq`: the four `_res` builds;
- `int8_i8cm`: the `_l_res` and `_m_res` builds;
- `float_gemm_fma`: the F32, F16 and BF16 `_res` builds; `float_gemm_coopmat`:
  the BF16 `_n128_res` and `_fa_res` builds;
- `rope`: the four `rope_f16_l2norm_*bda` builds.

So the fused `Linear` + `Add` tests are in B, although the table reads as if
they were covered. Only `f16_gemv`, `sg_gemv` and `moe_accumulate` run residual
builds. The table needs a check that every cased stem is one its case list
expects; without it, retiring by table lookup removes real coverage.
`docs/backlog/per-kernel-int8-cases.md` already lists the int8 residual builds
as open.

## A. Retire

Drop the equality assertion. Keep what else the test holds (kernel names, route,
bounds). Where nothing else is left, delete the test. Whether each covering case
was seen to fail on a planted mistake was not checked one by one: the retiring
change shows it, and adds a plant where the case has none (`sg_gemv` and the
`attn_decode` case have none of their own).

### Now, as it stands

| Test                                                                           | Covered by                                                                                | What stays, or caution |
| ------------------------------------------------------------------------------ | ----------------------------------------------------------------------------------------- | ---------------------- |
| `splitk_reduce_matches_its_host_sum` (`src/recorder/recorder_tests/matmul.rs`) | `kq_fma_gemm` (judges `splitk_reduce` at 2, 4 and 8 splits, with a planted dropped slice) | Delete.                |

### After a named small addition or run

Do not delete one of these by the table alone.

| Test                                                                                                   | Covered by                                                           | First, then what stays                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                   |
| ------------------------------------------------------------------------------------------------------ | -------------------------------------------------------------------- | ---------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| `moe_ffn_add_fusion_matches_unfused_path_small_m_and_batched` (`src/adapter/adapter_tests/fusion.rs`)  | `moe_accumulate`                                                     | The case calls the recorder, so an adapter that bound the wrong residual would pass: compare the fused output with a host reference inside the case's bound instead of dropping the check. Keep the route assertions.                                                                                                                                                                                                                                                                                                                                                                                                                    |
| `moe_residual_epilogues_match_unfused_accumulate_add_bit_for_bit` (`tests/moe_res_epilogue_parity.rs`) | `moe_accumulate` (runs the `_res`, `_scaled_res` and scatter builds) | Old widths are 510 and 512, the case runs 2048: add a ragged width (510) to the case.                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                    |
| `attn_flash_few_rows_matches_per_row_route_on_noisy_inputs` (`src/attn_flash_few_rows_tests.rs`)       | its own f64 reference bound                                          | The warp arm compares bits with the sg build and then `continue`s, so it never reaches the bounds: hold the warp builds to them like the others (remove the `continue`), then drop the comparison.                                                                                                                                                                                                                                                                                                                                                                                                                                       |
| `rows_and_the_emulation_leave_the_output_bits_alone` (`src/kernel_precision/sg_gemv.rs`)               | `sg_gemv`                                                            | Delete after a forced-wave64 run of the case.                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                            |
| `the_rotated_gemv_is_the_four_dispatches_bit_for_bit` (`src/recorder/exl3_tests.rs`)                   | `exl3_mmv`, `exl3_reduce_had`, `hadamard`                            | The cases run 256 outputs and up to 8 splits, the test 128 to 3072 and 64 splits: add 1024 and 3072 outputs and a 64-split case, then delete.                                                                                                                                                                                                                                                                                                                                                                                                                                                                                            |
| `the_adapter_fuses_a_decode_projection_unless_fold_of_refuses_it` (`src/recorder/exl3_tests.rs`)       | the same three                                                       | The cases call the recorder: compare the fused and the unfused outputs with a host reference inside the cases' bound. Keep the fold and refusal assertions, and the rewritten graphs' equality with the plain one (the same pipelines).                                                                                                                                                                                                                                                                                                                                                                                                  |
| `exl3_mmv_fuse_had_routes_and_matches_bit_for_bit` (`src/recorder/exl3_tests.rs`)                      | the same three                                                       | The same: judge both routes against a host reference. Keep the route assertions.                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                         |
| `attn_decode_is_bit_identical_to_attn_partial` (`tests/attn_decode_parity.rs`)                         | `attn_decode_builds_match_their_emulation` (added in `404d150c3`)    | Add to the case: a scale of 0 (the shader's 1/sqrt(hd) default; the case always passes the value itself), a window as wide as the depth or wider, a full-context cache with `cap` set, a chunk too short for one key-loop trip in the builds other than the hd128 sliding-window one (its 513-key shape has one), a depth past 16,384 keys, where the chunk length is clamped at 512 (`ATTN_DECODE_MAX_CHUNK`; the case stops there, the old test uses 16,416), and a planted mistake. Run it under RADV, on Xe1 and on MX550 (it has run under AMD Windows only). In work: infr-windows-9060xt is adding the missing cases on a branch. |
| `attn_decode_gqa_heads_are_bit_identical` (`tests/attn_decode_parity.rs`)                              | the same                                                             | The same. In the same work on infr-windows-9060xt.                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                       |
| `attn_decode_short_pipeline_is_bit_identical` (`tests/attn_decode_parity.rs`)                          | the same                                                             | The same, plus every leftover-key count of its `leftover_shapes` (last chunks of 1 to 10 keys at chunk 32). In the same work on infr-windows-9060xt.                                                                                                                                                                                                                                                                                                                                                                                                                                                                                     |
| `hadamard_vulkan_is_the_cpu_bits` (`infr-llama`, `tests/seam_op_parity/hadamard.rs`)                   | `hadamard`                                                           | Add an in-place run and a block below 32 to the case. Keep the grids past the workgroup limit as a split-grid test (split against unsplit).                                                                                                                                                                                                                                                                                                                                                                                                                                                                                              |

## B. Needs a case first

Grouped by missing case. The slice column points to "Slices" below. Paths are
under `crates/infr-vulkan/src/kernel_precision/` unless they say otherwise.

| Id  | Gap                                                          | Tests                   | Slice |
| --- | ------------------------------------------------------------ | ----------------------- | ----- |
| B1  | Residual `Linear` builds                                     | 2                       | S1    |
| B2  | Fused producer + Q8, and producers without a case            | 19 (1 in `infr-llama`)  | S2    |
| B3  | fp32 K-quant decode GEMVs                                    | 4                       | S3    |
| B4  | `attn_nc_fa` and rows-batched attention builds               | 5                       | S4    |
| B5  | Flash attention builds                                       | 8                       | S5    |
| B6  | Fused K/V cache writes and rope builds                       | 17                      | S6    |
| B7  | int8 GEMV and GEMM builds and formats                        | 8                       | S7    |
| B8  | Split attention: pointer, quantized and row-parameter builds | 10                      | S8    |
| B9  | EXL3, paged experts, shared expert, DeltaNet                 | 9                       | S9    |
| B10 | Model cases on the emulated gate, and `penalties`            | 34 (33 in `infr-llama`) | S10   |

### B1. Residual `Linear` builds

- **Missing case:** The `_res` builds listed above. Shapes: Q8_0 rows 1, 2, 4,
  8, 9, 16, 17 (the bands choose GEMV, multi-row GEMV, 16-row GEMV and GEMM),
  then Q4_0, Q4_K packed and Q6_K; F16, F32 and BF16 GEMMs at (64, 512) and
  (130, 512); `int8_i8cm` for Q4_0, Q8_0, Q4_K and Q6_K, `_m_res` at (64, 512)
  and (130, 512), `_l_res` at (130, 512) over two large-tile weight-row tiles.
  Residual terms join `Σ|t|` as one more addend.
- **Harness:** A residual field on `Int8Case` (`int8/cases.rs`) and `LinearRun`
  (`runner.rs`, `float_linear.rs`). The `_res` builds are reached with
  `kernels.vulkan.fuse_add` on and the pins of `linear_test_cfg`
  (`src/adapter/adapter_tests/host_parity.rs`), among them `mmv_mrow.min_m` 2
  and `mmv_mrow.max_m` 16; `MMV_TUNE` pins `min_m` to 3. `linear_test_cfg` also
  sets `coopmat = false`: the BF16 coopmat and `int8_i8cm` `_res` builds need it
  on (see `tests/coopmat_fused_add_parity.rs`). `LinearRun` has no streamed
  weight: add that route, or keep the `…_over_a_streamed_weight` test as
  streamed against resident.
- **Tests it retires (2):**
  - `src/adapter/adapter_tests/host_parity.rs`:
    `fused_linear_add_matches_unfused_for_every_row_band`,
    `fused_linear_add_matches_unfused_over_a_streamed_weight`

### B2. Fused producer + Q8, and producers without a case

- **Missing case:** `rmsnorm_q8`, `rmsnorm_wide_q8`, `rmsnorm_gate_q8`,
  `add_rmsnorm{,_wide}{,_q8}`, `rmsnorm_act_quant{,_wide}`, `act_quant{,_wide}`,
  `gelu_mul{,_fused}_q8`, `silu_mul{,_fused}_q8{,_weight_before}`,
  `mul_sigmoid_q8`, `head_gate{,_q8}`, `shortconv{,_par}_q8`,
  `hadamard{,_s128,_s512,_s1024}_q8` with a permutation, `attn_combine_q8`.
  Widths 512, 2048 and one ragged width, 1 and 4 rows. Where a build writes
  both, judge the float output by the producer's existing bound and the codes
  against the host quantizer run on the GPU's own float output. Where it writes
  only codes, allow the codes that the producer's bound allows.
- **Harness:** `elementwise/{norms,activations}.rs`, `exl3/hadamard.rs`,
  `recurrent.rs`, `moe/quantizers.rs`.
- **Tests it retires (19):**
  - `tests/rmsnorm_q8_parity.rs`:
    `rmsnorm_q8_matches_separate_rmsnorm_and_quant_q8_bit_for_bit`,
    `rmsnorm_gate_q8_matches_separate_rmsnorm_gate_and_quant_q8_bit_for_bit`,
    `hadamard_q8_matches_separate_hadamard_and_quant_q8_bit_for_bit`
  - `tests/hadamard_perm_parity.rs`:
    `grouped_hadamard_matches_host_permuted_hadamard_and_q8`
  - `src/recorder/recorder_tests/embed.rs`:
    `the_wide_hadamard_fallback_is_the_shuffle_build_bit_for_bit`
  - `tests/add_rmsnorm_parity.rs`:
    `add_rmsnorm_matches_add_then_rmsnorm_bit_for_bit`,
    `add_rmsnorm_q8_matches_add_then_rmsnorm_q8_bit_for_bit`
  - `src/adapter/adapter_tests/fusion.rs`:
    `add_rms_norm_graph_matches_unfused_path`
  - `src/recorder/exl3_tests.rs`:
    `a_folded_projection_leaves_the_add_before_a_norm_to_add_rmsnorm`
  - `tests/rmsnorm_act_quant_parity.rs`:
    `rmsnorm_act_quant_matches_rmsnorm_then_act_quant_bit_for_bit`
  - `tests/gelu_mul_q8_parity.rs`:
    `gelu_mul_q8_matches_gelu_mul_off_and_quant_q8_bit_for_bit`
  - `tests/silu_mul_q8_parity.rs`:
    `silu_mul_q8_matches_separate_activation_and_quant_q8_bit_for_bit`
  - `tests/mul_sigmoid_q8_parity.rs`:
    `mul_sigmoid_q8_matches_mul_sigmoid_and_quant_q8_bit_for_bit`
  - `tests/weight_before_silu_parity.rs`:
    `weight_before_silu_matches_moe_weight_scale_then_activation_bit_for_bit`
  - `tests/head_gate_q8_parity.rs`:
    `head_gate_q8_matches_head_gate_and_quant_q8_bit_for_bit`
  - `tests/shortconv_q8_parity.rs`:
    `shortconv_q8_matches_shortconv_and_quant_q8_bit_for_bit`
  - `tests/attn_combine_q8_parity.rs`:
    `attn_combine_q8_matches_separate_combine_and_quant_q8_bit_for_bit`
  - `src/adapter/adapter_tests/moe.rs`:
    `moe_ffn_batched_fused_act_q8_matches_outlier_reference_bit_for_bit`
  - `infr-llama/tests/seam_op_parity/norm_rope.rs`: `act_quant_parity`

### B3. fp32 K-quant decode GEMVs

- **Missing case:** `native_gemv_kq_fma*`, `native_gemv_kq_warp*`, their `_mrow`
  builds and the experimental `exp_native_gemv_kq_warp_i8_*`; Q4_K, Q5_K and
  Q6_K, 1, 2, 4, 7 and 8 rows, `k` 512, 1536, 2048. The host comparison these
  tests have is a fixed tolerance. That a verify row carries the decode row's
  bits is a separate promise (see D).
- **Harness:** A new `kq_gemv.rs` beside `kq_fma.rs`.
- **Tests it retires (4):**
  - `tests/kq_fma_gemv.rs`: `kq_fma_mrow_parity`,
    `kq_fma_verify_rows_match_decode_rows`, `kq_warp_gemv_and_mrow_parity`,
    `kq_warp_i8_gemv_and_mrow_parity`

### B4. `attn_nc_fa` and rows-batched attention builds

- **Missing case:** `attn_nc_fa_hd{128,256}` (one head), `_g4`, `_g2_r64`,
  `_g4_r64`, `_pvfull`, `attn_nc_fa_hd512*`; `attn_partial_mrows`,
  `attn_partial_mrows_c256_{g2,g4}` and their `_sg16` builds. Only `_g2` at 128
  and 256 and the plain `_c256{,_sg16}` builds have a case. Keys 512, 2048 and
  8192, GQA 1, 2 and 4, F16 K/V.
- **Harness:** Case lists in a new file under `attention/`, run through
  `attention/run.rs`.
- **Tests it retires (5):**
  - `src/recorder/recorder_tests/attention_nc_fa.rs`:
    `attention_prefill_nc_fa_gqa_is_bit_identical`,
    `attention_prefill_nc_fa_rows64_is_bit_identical`,
    `attention_prefill_nc_fa_pv_unroll_is_bit_identical`
  - `src/attn_mrows_gqa_tests.rs`: `attn_mrows_gqa_heads_are_bit_identical`,
    `attn_mrows_sg16_gqa_heads_are_bit_identical`

### B5. Flash attention builds

- **Missing case:** `attn_flash_sg{,_fa}`,
  `attn_flash_warp{,_bm32}{,_bda}{,_fa}`, `attn_flash_own_fold*`,
  `attn_flash_own{,_bm32}_fa`, `attn_flash_partial_{stage,bda}*`,
  `attn_flash_{partial,warp}_deq_*` (Q8 and the other quantized K/V),
  `attn_flash_reg*`. `attn_flash_warp_bm32` has a case that runs only where the
  64-row tile does not fit; `attn_flash.force_bm32` opens it elsewhere.
- **Harness:** A second new file under `attention/`.
- **Tests it retires (8):**
  - `src/recorder/recorder_tests/attention_flash.rs`:
    `attention_prefill_flash_gqa_fold_matches_cpu`,
    `attn_flash_warp_bm32_matches_bm64_bitwise`,
    `attn_flash_warp_bm32_fa_matches_bm64_fa_bitwise`,
    `attn_flash_sg_matches_warp_bitwise`,
    `attn_flash_sg_fa_matches_warp_fa_bitwise`,
    `attn_flash_stage_dequant_parity`, `attn_flash_warp_dequant_parity`,
    `attn_flash_coopmat_bda_parity`

### B6. Fused K/V cache writes and rope builds

- **Missing case:** `qk_norm_rope*` (plain, `_ff`, `_dyn`, `_interleaved`,
  `_bda`, `_q8`), `rmsnorm_kv_{f16,q8}*`,
  `rope_f16_{bda,ff_bda,strided,bias,dyn}*`, `rope_f16_l2norm*`, `rope_f16_q8*`,
  `rope_gain*`, `mla_kv_norm_rope_write*`, `indexer_kv_write*`, `lightning_*`.
  The `_interleaved` builds need no case if the shader goes, as
  [shader-audit-leftovers](../backlog/shader-audit-leftovers.md) asks: its
  entries in the tests that name it (the split grids one in C) go with it. F16
  output takes the norm and rope bounds plus one rounding; Q8 output takes the
  producer-and-codes rule of B2. Head sizes 64, 128 and 256, a wrapped ring, a
  non-zero position. The indexer's ids need a score margin above the bound.
- **Harness:** `elementwise/rope.rs` and a new `kv_write.rs`.
- **Tests it retires (17):**
  - `src/adapter/adapter_tests/kv_write_fusion.rs`:
    `fused_q8_k_writes_are_bit_identical_to_producer_plus_store_q8`,
    `fused_v_norm_writes_are_bit_identical_to_rmsnorm_plus_store`,
    `fused_llama4_l2norm_chain_is_bit_identical_to_unfused_chain`,
    `gemma4_copy_fold_v_norm_graph_matches_unfused_cache`,
    `llama4_chain_graph_matches_unfused_cache`,
    `replayed_qk_norm_rope_wraps_a_ring_cache`,
    `fused_mla_kv_norm_rope_write_matches_unfused_chain`,
    `fused_indexer_kv_write_matches_unfused_chain`,
    `fused_rope_gain_matches_rope_plus_mul_vec`,
    `fused_lightning_indexer_mask_matches_indexer_plus_mask`,
    `fused_mla_indexer_graph_matches_unfused_path`
  - `tests/strided_bias_parity.rs`: `strided_and_bias_rope_match_packed_on_gpu`,
    `strided_qk_norm_rope_matches_packed_on_gpu`,
    `strided_and_bias_write_kv_match_packed_on_gpu`,
    `bias_strided_rope_write_kv_matches_unfused_on_gpu`,
    `strided_qk_norm_rope_write_kv_matches_unfused_on_gpu`
  - `tests/kv_addr_parity.rs`: `qk_norm_rope_bda_matches_bound`

### B7. int8 GEMV and GEMM builds and formats

- **Missing case:** `native_mmv_mrow_*`, `native_mmv_*` and `native_mmv_mw_*`
  for Q2_K, Q3_K, Q4_K without packed metadata, Q5_K, Q5_0, Q4_1, Q5_1, IQ4_NL,
  IQ4_XS, Q2_0, PQ2_0 and the `native_mmv_q2` one-warp build; the `_m16` and
  `_fuseq` builds of the four covered formats. Rows 1, 2, 8 and 16; `k` on both
  sides of 2048 (the four-output layout switches there); an odd output count.
  For the GEMMs, a bound computed like the other cases' in place of the fixed
  `1e-5` of the term sum the tests use: `int8_i8cm` for Q5_K, Q3_K, Q2_K, Q2_0,
  PQ2_0, Q4_1, IQ4_NL and IQ4_XS and for the `_gfx12` builds; the Q8_0
  measurement kernel `native_gemm_i8cm_q8_0` (`gemm.i8_coopmat_q8`, which
  `int8_i8cm` pins off), bound, streamed and row-scale; and
  `native_gemm_mmq_wide`, which has no case, for Q4_K, Q6_K, Q5_0, Q5_1, Q8_0,
  Q2_0 and PQ2_0 at both tiles, plain and `-DACT_LO`.
- **Harness:** `int8/cases.rs`, `int8/weight.rs`, declared orders in
  `int8_order.rs`.
- **Tests it retires (8):**
  - `tests/mmv_q4k_meta.rs`: `packed_metadata_matches_scalar_exact`,
    `packed_metadata_fuseq_matches_scalar_exact`
  - `tests/mmv_row1_bit_identical.rs`: `mmv_row1_matches_mrow_row0_exact`
  - `tests/mmv_mrow_legacy_formats.rs`: `mmv_q2_warp_and_mrow_parity`
  - `src/kq_gemm_tests.rs`: `i8cm_kq_matches_its_decomposition`,
    `i8cm_q8_0_matches_its_decomposition`,
    `mmq_wide_matches_mmq_and_decomposition_across_all_20_builds`
  - `tests/weight_addr_parity.rs`: `i8cm_matches_resident`

### B8. Split attention: pointer, quantized and row-parameter builds

- **Missing case:** `attn_kv_*_bda`, `attn_partial_{bda,bda_rx,rx}`,
  `attn_partial_{kq8,vq8,q8,ml}*`, `attn_partial_mrows_c256_bda*`,
  `attn_partial_dyn*`; F16, Q8 and one block format for K and V. The planar Q8
  store is a second build with its own division for the scale, so its codes and
  scales are judged against the host quantizer (`store_q8*`, static and
  replayed).
- **Harness:** A third new file under `attention/`; the store in
  `moe/quantizers.rs`.
- **Tests it retires (10):**
  - `src/recorder/recorder_tests/attention_split_kv.rs`:
    `attn_partial_rows_x_matches_bitwise`
  - `tests/kv_addr_parity.rs`: `attn_kv_bda_matches_bound_f16`,
    `attn_kv_bda_matches_bound_q8`, `kv_isa_probe`,
    `attn_partial_bda_matches_bound_f16`, `attn_partial_bda_matches_bound_q8`,
    `attn_partial_mainline_matches_prepass`,
    `attn_partial_mrows_bda_matches_bound`, `attn_partial_isa_probe`
  - `tests/kv_q8_roundtrip.rs`: `planar_q8_store_replay_tape_matches_static`

### B9. EXL3, paged experts, shared expert, DeltaNet

- **Missing case:** `exl3_mmv_w{1,2,4}_res`, `exl3_mmv_mrow_w{1,2,4}{,_res}` (2
  to 8 rows), `exl3_reduce_had_res`; `native_gemm_mmq_*_xpg*` and
  `native_mmv_id*` or `native_idm_*_paged` for the small-row arm;
  `moe_shared_expert_add`; `deltanet_decode{,_strided}` and `deltanet_strided`.
- **Harness:** `exl3/gemv.rs`, `moe_mmq.rs`, `moe/accumulate.rs`,
  `recurrent.rs`.
- **Tests it retires (9):**
  - `src/recorder/exl3_tests.rs`:
    `exl3_mmv_res_matches_mmv_plus_add_bit_for_bit`,
    `exl3_mmv_rotated_res_matches_rotated_plus_add_bit_for_bit`,
    `the_adapter_fuses_trailing_residual_add_into_exl3_reduce_had_res`,
    `exl3_mmv_mrow_matches_single_row_bit_for_bit`,
    `exl3_adapter_routes_mrow_and_matches_per_row_bit_for_bit`
  - `src/adapter/adapter_tests/moe_paged_ab.rs`:
    `whole_layer_ab_prefill_matches_touch_all_across_mmap_and_host_modes`,
    `whole_layer_ab_small_m_prefill_matches_touch_all`
  - `tests/moe_shared_expert_add_parity.rs`:
    `moe_shared_expert_add_fusion_matches_unfused_path_bit_for_bit`
  - `src/ssm_tests.rs`: `deltanet_decode_matches_cpu_and_deltanet`

### B10. Model cases on the emulated gate, and `penalties`

- **Missing case:** See "Model cases" below. A model case is scored against the
  emulated reference and adds no `TABLE` row, so it waits for plan 23 S9
  ([23](23-tolerance-by-data-type.md)). The `penalties` case does not.
- **Harness:** `crates/infr-llama/tests/gpu_tolerance.rs`.
- **Also in this slice, in no count:** tests that demand no equality but require
  the same top token beside a guessed bound, against the production CPU path.
  `gpu_seam_matches_cpu_bitnet`, and in `tests/synthetic_deepseek2/`
  `gpu_synthetic_deepseek2_matches_cpu`, `…_deepseek32_…`,
  `…_deepseek4_bf16_router_…`, `…_deepseek4_ratio0_…` and
  `…_deepseek4_hash_routing_…`.

- **Tests it retires (34):**
  - `tests/sample_topk.rs`: `penalties_matches_host_repeat_presence_frequency`
  - `infr-llama/src/seam/runner/runner_tests/decode.rs`:
    `chained_penalties_match_host_vulkan`,
    `chained_penalties_overflow_matches_host_vulkan`
  - `infr-llama/tests/cpu_backend/llama.rs`: `gpu_seam_matches_cpu_llama`,
    `gpu_seam_matches_cpu_smollm3`
  - `infr-llama/tests/cpu_backend/qwen3.rs`: `gpu_seam_matches_cpu_qwen2`,
    `gpu_seam_matches_cpu_qwen3_iq4xs`, `gpu_seam_matches_cpu_qwen3_q2k`,
    `gpu_seam_matches_cpu_qwen3_q8_0_i8coopmat`, `gpu_seam_bf16_matches_cpu`
  - `infr-llama/tests/cpu_backend/dense_stream.rs`:
    `gpu_seam_dense_stream_matches_resident_qwen3_14b`
  - `infr-llama/tests/cpu_backend/gemma.rs`: `gpu_seam_matches_cpu_gemma3`,
    `gpu_seam_matches_cpu_gemma3_q2k_iq4nl`, `gpu_seam_matches_cpu_gemma4`,
    `gpu_seam_matches_cpu_gemma4_e2b`
  - `infr-llama/tests/cpu_backend/kv.rs`: `gpu_seam_kv_reuse_matches_fresh`,
    `gpu_seam_multi_slot_prefix_sharing`
  - `infr-llama/tests/cpu_backend/lfm3.rs`:
    `gpu_seam_lfm3_session_extends_past_the_window`
  - `infr-llama/tests/cpu_backend/qwen35.rs`: `unified_qwen35_session_no_rewind`
  - `infr-llama/tests/cpu_backend/ernie.rs`:
    `gpu_seam_matches_cpu_ernie4_5_moe_tokens`,
    `gpu_seam_paged_ernie4_5_moe_matches_resident`,
    `gpu_seam_paged_moe_fills_until_wholly_resident`
  - `infr-llama/tests/cpu_backend/qwen3moe.rs`: `gpu_seam_golden_qwen3moe`,
    `gpu_seam_paged_moe_matches_resident_and_cpu`,
    `gpu_moe_promotes_a_layer_after_the_ballast_frees`,
    `gpu_seam_paged_moe_host_tier_matches_resident`
  - `infr-llama/tests/cpu_backend/llama4.rs`:
    `gpu_seam_paged_moe_matches_scout_oracle`
  - `infr-llama/tests/synthetic_deepseek2/mistral4.rs`:
    `gpu_synthetic_mistral4_fused_expert_bank_pages`
  - `infr-llama/tests/gpu_tolerance.rs`:
    `gpu_seam_tolerance_paged_experts_are_the_resident_bits`,
    `gpu_seam_tolerance_paged_experts_beside_a_rewritten_bank_are_the_resident_bits`
  - `infr-llama/tests/cpu_backend/mtp.rs`: `mtp_head_cpu_vulkan_parity`
  - `infr-llama/tests/cpu_backend/multi_gpu.rs`:
    `pipeline_matches_single_device`, `tensor_parallel_matches_single_device`,
    `expert_parallel_matches_single_device`

#### Model cases

| Missing case                                                                                                                                                                                                                                                  | Tests that wait for it                                                                                                                                              |
| ------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- | ------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| Llama 3.2 at Q8_0 (the Q4_K_M model has table rows but no gate test: `docs/backlog/llama32-tolerance-test.md`)                                                                                                                                                | `gpu_seam_matches_cpu_llama`                                                                                                                                        |
| SmolLM3, Qwen2, Gemma 4, Gemma 4 E2B                                                                                                                                                                                                                          | the four `gpu_seam_matches_cpu_*` tests of those names                                                                                                              |
| Qwen3 at IQ4_XS and Q2_K ([diagnosis](../backlog/qwen3-q2k-near-tie-prompt.md)), Q8_0 and BF16; Gemma 3 at Q2_K and IQ4_NL. The Q8_0 case pins `gemm.i8_coopmat_q8`, or it never runs that tile                                                               | the matching `gpu_seam_matches_cpu_*` tests, `gpu_seam_bf16_matches_cpu`, `gpu_seam_dense_stream_matches_resident_qwen3_14b` (its CPU half; the streamed half is C) |
| Gemma 3 at Q4_K_M: `gpu_seam_tolerance_gemma3` exists, on measured rows                                                                                                                                                                                       | `gpu_seam_matches_cpu_gemma3`                                                                                                                                       |
| A session continued from an earlier turn, scored like a fresh one, at another chunk shape                                                                                                                                                                     | `gpu_seam_kv_reuse_matches_fresh`, `gpu_seam_multi_slot_prefix_sharing`, `gpu_seam_lfm3_session_extends_past_the_window`, `unified_qwen35_session_no_rewind`        |
| A real MoE model (ERNIE 4.5 21B, Qwen3-30B, Scout), resident and paged. Whether the gate runs one is the owner's call, and a paged model cannot be forced: `execute_paged_moe` refuses `expert_ids` ([blind spots](../backlog/tolerance-gate-blind-spots.md)) | the ERNIE 4.5 MoE, Qwen3 MoE, Llama 4 Scout, Mistral 4 and `paged_experts` tests                                                                                    |
| Multi-GPU: pipeline, tensor-parallel and expert-parallel runs scored like one device                                                                                                                                                                          | the three `*_matches_single_device` tests                                                                                                                           |
| The MTP head's logits                                                                                                                                                                                                                                         | `mtp_head_cpu_vulkan_parity`                                                                                                                                        |
| `penalties*`: a per-kernel case, one multiply or divide and one add per listed id; then the chained tests keep only the ids fed back                                                                                                                          | `penalties_matches_host_repeat_presence_frequency`, the two `chained_penalties_*` tests                                                                             |

Paged and resident experts run different builds, so their equality is B. A paged
run against a paged run from another memory tier uses the same builds: rewritten
that way, the tier tests become C and need no real MoE case.

`gpu_seam_paged_moe_matches_scout_oracle` compares with a recorded llama.cpp
prefix. `gpu_seam_bf16_matches_cpu`,
`gpu_seam_paged_moe_matches_resident_and_cpu` and `mtp_head_cpu_vulkan_parity`
compare with the production CPU path, not reference mode; so do the
`dense_stream.rs` tests below.

#### Halves that wait

These tests stay in C for their GPU-against-GPU comparison, which stays for
good: streamed and system-placement runs are the same kernels on moved weights.
Their comparison with the CPU's tokens goes with a model case:

- `gpu_seam_dense_stream_matches_resident_and_cpu` and
  `system_placement_disables_paging_and_streaming_and_matches_cpu` compare with
  the CPU on every card. Their case is Qwen3-1.7B on the emulated gate.
- `gpu_seam_dense_stream_host_tier_matches_resident`,
  `…_holding_every_block_replays` (its Qwen3-1.7B leg),
  `…_prefill_matches_resident` and `…_prefill_layer_major_matches_chunk_major`
  compare with the CPU where the resident run does not fit the card. There it is
  their only reference, so it goes only once that case can score a streamed run,
  and the emulated reference is then what they compare with.

## C. Keep

Exact because nothing rounds, or because the same pipeline runs twice on one
device.

### `infr-vulkan` (148)

| File                                                | Tests | Why exactness is right                                                                                                                                                                                                                                                                    |
| --------------------------------------------------- | ----- | ----------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| `src/adapter/adapter_tests/act_arena.rs`            | 4     | The same graph and pipelines at other buffer offsets; the planted overlaps must differ.                                                                                                                                                                                                   |
| `src/adapter/adapter_tests/host_parity.rs`          | 1     | One F32 to F16 conversion, in the rounding mode the backend asks for where the driver offers it.                                                                                                                                                                                          |
| `src/adapter/adapter_tests/moe.rs`                  | 2     | A switch set to its default must select the same kernels, which then give the same bits.                                                                                                                                                                                                  |
| `src/adapter/adapter_tests/moe_paged_ep.rs`         | 1     | A resident replay against a resident replay after the pager is dropped.                                                                                                                                                                                                                   |
| `src/adapter/adapter_tests/moe_paged_handoff.rs`    | 1     | The same expert kernels, recorded once or replayed, hit or miss.                                                                                                                                                                                                                          |
| `src/adapter/adapter_tests/op_tap.rs`               | 2     | A captured copy equals the bytes it was copied from.                                                                                                                                                                                                                                      |
| `src/adapter/adapter_tests/replay.rs`               | 1     | The same tape on other buffers.                                                                                                                                                                                                                                                           |
| `src/kernel_precision/elementwise.rs`               | 2     | Argmax ids, and copies that do no arithmetic.                                                                                                                                                                                                                                             |
| `src/kernel_precision/exl3.rs`                      | 1     | Weight decode: an exact product and one correctly rounded add.                                                                                                                                                                                                                            |
| `src/kernel_precision/int8_order.rs`                | 1     | Block sums of integer codes, small enough to be exact in any order.                                                                                                                                                                                                                       |
| `src/kernel_precision/moe.rs`                       | 1     | Quantizer codes and scales through the exact division helper.                                                                                                                                                                                                                             |
| `src/kernel_precision/sg_gemv.rs`                   | 1     | The same specialization, cut into two dispatches.                                                                                                                                                                                                                                         |
| `src/kq_gemm_tests.rs`                              | 5     | Quantizer codes, ties and scales by the exact division rule.                                                                                                                                                                                                                              |
| `src/lib_tests/buffer.rs`                           | 3     | Bytes copied.                                                                                                                                                                                                                                                                             |
| `src/lib_tests/kv.rs`                               | 1     | Bytes copied through the address.                                                                                                                                                                                                                                                         |
| `src/lib_tests/staging.rs`                          | 2     | Bytes copied.                                                                                                                                                                                                                                                                             |
| `src/ops.rs`                                        | 3     | Uploaded table bytes, buffer binding, and a quotient whose contract is correct rounding.                                                                                                                                                                                                  |
| `src/recorder/exl3_tests.rs`                        | 4     | Codebook and dequant bits (exact decode), split grids, and which tuning a wrapper reads.                                                                                                                                                                                                  |
| `src/recorder/recorder_tests/attention_nc_fa.rs`    | 2     | The same pipeline twice, and the same dispatch cut into submits.                                                                                                                                                                                                                          |
| `src/recorder/recorder_tests/attention_split_kv.rs` | 1     | The same combine pipeline, split grid against whole grid.                                                                                                                                                                                                                                 |
| `src/recorder/recorder_tests/embed.rs`              | 2     | Fold against element path (copied values), split grid against whole grid.                                                                                                                                                                                                                 |
| `src/recorder/recorder_tests/grids.rs`              | 1     | Split wide grids of the same pipelines.                                                                                                                                                                                                                                                   |
| `src/recorder/recorder_tests/matmul.rs`             | 4     | The same tile or row kernel, split, chunked or at another address.                                                                                                                                                                                                                        |
| `src/recorder/recorder_tests/moe.rs`                | 4     | Ids, indirect arguments and band remaps.                                                                                                                                                                                                                                                  |
| `src/run_decode_tests.rs`                           | 1     | Every byte value of an integer run decoder.                                                                                                                                                                                                                                               |
| `src/tp/tp_tests.rs`                                | 1     | `x + x`, exact in floating point.                                                                                                                                                                                                                                                         |
| `src/uma_probe.rs`                                  | 1     | Probe; bytes read back.                                                                                                                                                                                                                                                                   |
| `src/wddm_probe.rs`                                 | 1     | Probe; bytes read back.                                                                                                                                                                                                                                                                   |
| `tests/bonsai_prefill_int8_parity.rs`               | 2     | The same dispatch twice.                                                                                                                                                                                                                                                                  |
| `tests/coopmat_fused_add_parity.rs`                 | 1     | Split grid against whole grid into one padded destination.                                                                                                                                                                                                                                |
| `tests/dense_float_stream_parity.rs`                | 4     | The same kernels on a streamed or a resident weight address.                                                                                                                                                                                                                              |
| `tests/dense_tier_parity.rs`                        | 1     | Staged bytes.                                                                                                                                                                                                                                                                             |
| `tests/first_forward_split.rs`                      | 1     | The same dispatches in more submits.                                                                                                                                                                                                                                                      |
| `tests/grid_mmq_parity.rs`                          | 1     | The same dispatch twice.                                                                                                                                                                                                                                                                  |
| `tests/i8cm_legacy_parity.rs`                       | 1     | The same dispatch twice.                                                                                                                                                                                                                                                                  |
| `tests/i8cm_q2_0_parity.rs`                         | 1     | The same dispatch twice.                                                                                                                                                                                                                                                                  |
| `tests/interconnect_probe.rs`                       | 3     | Bytes copied between devices.                                                                                                                                                                                                                                                             |
| `tests/kv_addr_parity.rs`                           | 6     | Stores and dequants: one conversion or one integer code per element. The Q8 store shares its division between both builds.                                                                                                                                                                |
| `tests/mmq_wide_bn_determinism.rs`                  | 1     | The same dispatch twice.                                                                                                                                                                                                                                                                  |
| `tests/mmv_mrow_legacy_formats.rs`                  | 1     | The same kernel, rows chunked against separate calls.                                                                                                                                                                                                                                     |
| `tests/mmv_mw_parity.rs`                            | 1     | The same dispatch twice.                                                                                                                                                                                                                                                                  |
| `tests/moe_fill_parity.rs`                          | 3     | Expert bytes in the arena.                                                                                                                                                                                                                                                                |
| `tests/moe_mmq_q2_0_parity.rs`                      | 1     | The same dispatch twice.                                                                                                                                                                                                                                                                  |
| `tests/moe_mmq_q6k_parity.rs`                       | 1     | The same dispatch twice.                                                                                                                                                                                                                                                                  |
| `tests/moe_tier_parity.rs`                          | 5     | Expert bytes in the arena, and cache counts.                                                                                                                                                                                                                                              |
| `tests/nc_gemm_parity.rs`                           | 4     | The same dispatch twice, or at another weight offset.                                                                                                                                                                                                                                     |
| `tests/paged_early_submit.rs`                       | 4     | The same dispatches in more submits.                                                                                                                                                                                                                                                      |
| `tests/quant_emulation_parity.rs`                   | 1     | It holds the quantizer's emulation to the card's own rounding, which the emulated reference rests on.                                                                                                                                                                                     |
| `tests/rmsnorm_q8_parity.rs`                        | 1     | The same pipeline, in place or not.                                                                                                                                                                                                                                                       |
| `tests/sample_topk.rs`                              | 4     | Tie rules and the overflow marker; no token depends on a rounded probability.                                                                                                                                                                                                             |
| `tests/streamed_nc_gemm.rs`                         | 6     | The same kernels on a streamed or a resident weight address.                                                                                                                                                                                                                              |
| `tests/warp_gemm_parity.rs`                         | 1     | The same pipeline at two addresses.                                                                                                                                                                                                                                                       |
| `tests/weight_addr_parity.rs`                       | 29    | One pipeline at a resident or an offset weight address (most bound-weight calls resolve the address and take the same build), and repacked format codes. Two tests compare two builds: `i8cm_matches_resident`, in B7, and `repack_matches_resident`, whose output is the repacked codes. |
| `tests/weight_dequant_parity.rs`                    | 2     | Scale times code is exact in F32, so one correctly rounded add is left, fused or not.                                                                                                                                                                                                     |
| `tests/work_split_parity.rs`                        | 8     | The same dispatches, split into more submits.                                                                                                                                                                                                                                             |

### `infr-llama` (54)

| File                                          | Tests | Why exactness is right                                                                                      |
| --------------------------------------------- | ----- | ----------------------------------------------------------------------------------------------------------- |
| `src/seam/logits_tests.rs`                    | 6     | The same recording; only where the logits are read back differs.                                            |
| `src/seam/model/max_vram_tests/spill.rs`      | 1     | The same kernels on a K/V cache in host memory.                                                             |
| `src/seam/runner/runner_tests/decode.rs`      | 5     | The same tape, chained or stepped, with the same draws.                                                     |
| `src/seam/runner/runner_tests/snapshot.rs`    | 7     | Which cached state a session resumes from; the copied state is the same bytes.                              |
| `src/seam/session_state_tests.rs`             | 1     | Copied K/V bytes, then the same decode tape.                                                                |
| `tests/cpu_backend/dense_stream.rs`           | 7     | The same kernels on streamed or resident weights. Some also compare with the CPU (B10, "Halves that wait"). |
| `tests/cpu_backend/diffusion_gemma.rs`        | 1     | Replay against the static recording of the same pipelines.                                                  |
| `tests/cpu_backend/gemma.rs`                  | 1     | The same kernels on streamed weights, same chunks.                                                          |
| `tests/cpu_backend/mtp.rs`                    | 1     | The same draft tape, chained or stepped.                                                                    |
| `tests/gpu_tolerance.rs`                      | 4     | Replay against static, and which routing a run took.                                                        |
| `tests/hf_safetensors.rs`                     | 1     | The same dense weights from two containers, the same kernels.                                               |
| `tests/mapped_release.rs`                     | 1     | The same run with the file pages released.                                                                  |
| `tests/planted/greedy.rs`                     | 2     | An untouched run must repeat itself, so that a planted fault is the only difference.                        |
| `tests/planted/mod.rs`                        | 5     | The same.                                                                                                   |
| `tests/quant_kv_parity.rs`                    | 1     | Integer codes of the K/V stores.                                                                            |
| `tests/seam_op_parity/linear.rs`              | 1     | A shared quantized input against one quantized again: the same quantizer and GEMV.                          |
| `tests/synthetic_deepseek2/mistral_large3.rs` | 1     | A parameter that must not reach the graph.                                                                  |
| `tests/synthetic_deepseek2/vulkan.rs`         | 1     | A uniform bias must not change the routing.                                                                 |
| `tests/synthetic_float_stream.rs`             | 7     | The same kernels on streamed or resident weights, and replay against recording.                             |

Not established here: that every driver compiles one pipeline to one machine
code when only its submit differs. Drivers that recompile in the background
would break C, and no such failure is on record in the docs read.

## D. What would decide it

- **Calibration of the emulated gate, per kernel** (2)
  `src/kernel_precision/int8_order.rs`:
  `int8_mmv_reproduces_its_order_bit_for_bit`,
  `quant_q8_block_sums_are_the_subgroup_adds_tree`: they show that the emulation
  adds in the order the device does, which is what the gate's narrow bounds rest
  on. Decided 2026-12-27: they stay exact, with the drivers they hold on named,
  since the computed bounds rest on them.
- **The same, on real models** (6) `tests/gpu_op_tap.rs`:
  `every_int8_linear_with_a_declared_order_is_bit_equal_to_the_emulation_along_a_gemma3_run`,
  `every_int8_linear_with_a_declared_order_is_bit_equal_to_the_emulation_along_a_gemma3_ub32_run`,
  `every_int8_linear_with_a_declared_order_is_bit_equal_to_the_emulation_along_an_ernie_run`,
  `every_int8_linear_with_a_declared_order_is_bit_equal_to_the_emulation_along_an_ernie_ub32_run`,
  `every_int8_linear_with_a_declared_order_is_bit_equal_to_the_emulation_along_a_bonsai2_run`,
  `every_int8_linear_with_a_declared_order_is_bit_equal_to_the_emulation_along_a_bonsai2_pq2_0_run`.
  The same decision settles them.
- **Sampled token ids** (8) `tests/sample_topk.rs`: `sample_topk_matches_host`,
  `sample_topk_cuts_top_p_before_temperature`, `sample_topk_zero_matches_host`,
  `sample_topk_zero_full_vocab_denominator_and_small_n`,
  `sample_topk_chain_zero`, `sample_topk_min_p_matches_host`,
  `sample_topk_chain_min_p`; `tests/dg_eb_sample.rs`:
  `dg_eb_sample_matches_host_reference`: an id flips when a draw lands within
  the device's `exp` error of a boundary. Compute each draw's distance to the
  nearest boundary: if all exceed the allowed error, assert that and the tests
  are C; else pick other draws.
- **The same, through the graph** (1) `tests/seam_op_parity/eb_sample.rs`:
  `eb_sample_parity`: the same margin check.
- **Speculative decode equals plain greedy** (1) `tests/cpu_backend/mtp.rs`:
  `mtp_spec_matches_target_only_greedy`: whether equal bits between the verify
  and the decode rows stay a promise. MTP is parked and the test already fails
  at shallow depth on int8 noise (`docs/backlog/mtp-verify-bit-identity.md`).
  The answer also governs the verify halves of B3 and
  `mmv_row1_matches_mrow_row0_exact`.
- **A benchmark that asserts variant bits** (1) `tests/decode_gemv_bw.rs`:
  `decode_gemv_bw`: move the variants to a case or drop the assertion; a
  benchmark is not a gate.

## `infr-metal`

263 ignored tests; nearly all use a relative tolerance. 24 demand equality: 17
in C, 7 in D, none in A or B. They run on Apple hardware only, so CI is the only
evidence.

| File                              | Tests | Why exactness is right                                                    |
| --------------------------------- | ----- | ------------------------------------------------------------------------- |
| `src/exec/exec_tests.rs`          | 2     | Replay on other inputs; a refusal.                                        |
| `tests/backend.rs`                | 2     | Bytes copied.                                                             |
| `tests/parity/attention.rs`       | 1     | The same pipeline, a masked row poisoned or not.                          |
| `tests/parity/attention_kv.rs`    | 2     | F16 store: one conversion. One cache bound as K and V: the same pipeline. |
| `tests/parity/compress_pool.rs`   | 2     | Copied rows, and zeros.                                                   |
| `tests/parity/elementwise.rs`     | 4     | One correctly rounded operation, or a copy.                               |
| `tests/parity/empty_tensors.rs`   | 1     | Adding nothing.                                                           |
| `tests/parity/resident_decode.rs` | 2     | Argmax id; a sampler whose math runs on the host.                         |
| `tests/pcache.rs`                 | 1     | The same pipelines, reloaded.                                             |

`infr-llama`'s `metal_kv_scratch_paths_are_coherent` is in no count, since it is
not `#[ignore]`d: it asks Metal for the CPU reference's exact text per KV type
(Llama 3.2 Q8_0), and needs a Metal case per KV type. It waits for someone with
Apple hardware.

D (7):

- **Sampled token ids** (5) `tests/parity/resident_decode.rs`:
  `sample_f32_matches_cpu`, `sample_f32_vocab_split_matches_cpu`,
  `sample_f32_cuts_top_p_before_temperature`, `sample_f32_applies_min_p`,
  `sample_f32_vocab_split_clamps_large_top_k`: the margin check above.
- **Top-k ids and mask against the CPU** (1) `tests/parity/indexer.rs`:
  `lightning_indexer_parity`: whether the kept and dropped scores are further
  apart than the score's bound.
- **Q8 cache bytes against the CPU** (1) `tests/parity/attention_kv.rs`:
  `writekv_q8_parity`: whether the shader's division is exact under fast math;
  if not, allow one code and one last place of the scale.

## Slices

Ordered by risk covered per effort. After S1, each has its own files, so the
rest can run side by side; `precision_table/table.rs` and the backlog lists are
shared, and their conflicts are settled at landing. Paths are under
`crates/infr-vulkan/src/kernel_precision/`.

| Slice | Work                                                                        | Files                                                                                                                                                                                                                                                                                                                                                  | Closes | Tests retired | Machine                                                                   |
| ----- | --------------------------------------------------------------------------- | ------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------ | ------ | ------------- | ------------------------------------------------------------------------- |
| S1    | Residual `Linear` builds, and a host guard that every cased stem has a case | `../precision_table/table.rs`, `../kernel_precision.rs`, `runner.rs`, and every file with a case list: `float_linear.rs`, `kq_fma.rs`, `f16_gemv.rs`, `sg_gemv.rs`, `int8.rs`, `int8/cases.rs`, `moe_mmq.rs`, `moe/{router,quantizers,accumulate}.rs`, `exl3/{dequant,gemv,hadamard}.rs`, `recurrent.rs`, `attention.rs`, `attention/`, `elementwise/` | B1     | 2             | RX 7900 XTX and Raphael, RADV; then the RX 9060 XT for the coopmat builds |
| S2    | Fused producer + Q8, `add_rmsnorm`, `act_quant`, `head_gate`                | `elementwise/{norms,activations}.rs`, `exl3/hadamard.rs`, `recurrent.rs`, `moe/quantizers.rs`                                                                                                                                                                                                                                                          | B2     | 19            | Raphael; one check run on each other driver                               |
| S3    | fp32 K-quant decode GEMVs                                                   | new `kq_gemv.rs`                                                                                                                                                                                                                                                                                                                                       | B3     | 4             | Xe1 (their default route) and MX550                                       |
| S4    | `attn_nc_fa` and rows-batched builds                                        | new `attention/nc_fa_cases.rs`                                                                                                                                                                                                                                                                                                                         | B4     | 5             | Raphael, Xe1, MX550                                                       |
| S5    | Flash builds                                                                | new `attention/flash_cases.rs`                                                                                                                                                                                                                                                                                                                         | B5     | 8             | RX 9060 XT under RADV and Windows; RX 7900 XTX for its own rows           |
| S6    | Fused K/V writes and rope builds                                            | `elementwise/rope.rs`, new `kv_write.rs`                                                                                                                                                                                                                                                                                                               | B6     | 17            | RX 7900 XTX or Raphael                                                    |
| S7    | int8 GEMV and GEMM formats and builds                                       | `int8/weight.rs`, `int8_order.rs`, new `int8/format_cases.rs`                                                                                                                                                                                                                                                                                          | B7     | 8             | RX 9060 XT under Windows (it regroups sums; the `_gfx12` builds) and RADV |
| S8    | Split attention: pointer, quantized and row-parameter builds                | new `attention/split_cases.rs`, new `kv_store.rs`                                                                                                                                                                                                                                                                                                      | B8     | 10            | MX550 or Xe1                                                              |
| S9    | EXL3 residual and multi-row, paged experts, shared expert, DeltaNet         | `exl3/gemv.rs`, `moe_mmq.rs`, `moe/accumulate.rs`, new `deltanet_decode.rs`                                                                                                                                                                                                                                                                            | B9     | 9             | RX 7900 XTX                                                               |
| S10   | Model cases on the emulated gate, and `penalties`                           | `crates/infr-llama/tests/gpu_tolerance.rs`, new `penalties.rs`                                                                                                                                                                                                                                                                                         | B10    | 34            | RX 7900 XTX first; then every card                                        |

- S1 comes first: its guard says which other rows overclaim. It lands before S2,
  S6 and S9 start, since they share files with it, and S7 follows the residual
  field it adds to `int8/cases.rs`. The rest do not wait.
- S1's guard is host-only, in `kernel_precision.rs` beside
  `the_table_and_the_harness_name_the_same_cases`: it collects the stems each
  case list expects over every capability combination and compares them with the
  stems of the table rows that name a case. The GPU cases already check that
  what they dispatched is what they expected. It would fail today on stems that
  no case runs (the `rope_f16_l2norm_*bda` builds among them, which S6 covers):
  S1 sets every stem that no case runs to `case: None` with a reason, and a
  later slice restores it.
- S4, S5 and S8 keep their case lists apart, so `attention/cases.rs`, `run.rs`
  and `reference.rs` change only when a build needs a new input; one session
  lands those edits.
- A case retires its test only after it has passed on every driver the test
  guarded, with a planted fault seen to fail on one.
- S10's model cases wait for plan 23 S9; `penalties` does not. Then start with
  the small models and the continued session. The MoE cases wait for the owner.
- The A list needs no slice of its own. One goes at once; each of the other
  eleven goes with the addition or run its row names.

## The five most important gaps

1. **Residual `Linear` builds (B1).** The add after a `Linear` is fused by
   default, so most prefill and decode runs use them; the table claims coverage
   that does not exist, and what guards them is the equality tests of B1 and B7
   and, for the coopmat tiles, `coopmat_fused_add_parity.rs` at a fixed 1e-5.
2. **Fused producer + Q8 (B2).** Every int8 forward takes its codes from these.
   None of the fused builds has a case.
3. **Flash builds (B5).** The tuning table selects `sg_rows` and `gqa_fold` on
   RDNA3 and the 32-row tile on RDNA4. Each is held only to another build.
4. **`attn_nc_fa`, rows-batched attention and fp32 K-quant decode (B3, B4).**
   Default routes on Xe1, MX550 or Raphael, drivers that order sums differently
   from the ones the pairs were written on.
5. **Fused K/V writes (B6).** An error here stays in the cache for the whole
   session. 17 tests wait on it.

After these: no gate scores a continued session or a real MoE model, resident or
paged.

## Method and checks

- Universe: tests marked `#[ignore`. `grep -rn '#\[ignore'` gives 703 lines in
  `infr-vulkan`, 288 in `infr-llama` (one is not a test) and 263 in
  `infr-metal`. A script that extracts test functions finds 703 and 287.
  `infr-cli`, `infr-core` and `infr-cpu` have ignored tests, none of them GPU
  tests; `infr-server` has none.
- Search: each test body, with the helpers of the same file it calls, against
  `to_bits`, `bit_equal`, `bits_eq`, "bit identical", "bit for bit", `bitwise`,
  "byte identical", `offset_invariant`, `matches_resident`, `unfused`, `golden`,
  and `assert_eq!` on `got`, `out`, `want`, `ids`, `text` or `logits`.

| Crate         | Tests that match | Of them classified | Match, not an equality claim | Classified without a match |
| ------------- | ---------------- | ------------------ | ---------------------------- | -------------------------- |
| `infr-vulkan` | 277              | 208                | 69                           | 44                         |
| `infr-llama`  | 119              | 73                 | 46                           | 24                         |
| `infr-metal`  | 19               | 14                 | 5                            | 10                         |

- Matches left out were read: they hold a stated tolerance, compare lengths,
  build F16 inputs, check a route or a refusal, plant a fault, measure, or run
  on the CPU only. Two of those have a small exact part (untouched rows keep
  their marker): `attn_temp_matches_the_reference_factor` and
  `matmul_fma_wide_matches_fma_and_cpu`.
- Tests without a match were found by reading names and bodies in the same
  files. An equality assertion with neither the words nor the variable names
  above, in a file with no other hit, could have been missed.
- Also left out of the counts: tests that require the same top token beside a
  guessed bound, on the production CPU path. They are listed in B10.
- Not done: no build, test or GPU run. "Covered" means that the case dispatches
  the build and judges its output, read from the code; the shapes were compared
  by reading, not by a run.
