# Vulkan format completeness and next-generation kernels

**Status:** done for all actionable items (2026-12-30; Slices 1–5 done, except
RDNA4 FP8 KV which remains gated on owner decision in
[`rdna4-matrix-units`](../backlog/rdna4-matrix-units.md)). Follows
[`docs/internals/shader-guidelines.md`](../internals/shader-guidelines.md):
single-body `#ifdef` variants, `spirv-val` (`shader_builtin_lint`), CPU/oracle
parity (`seam_op_parity`), `precision_table.rs` / `precision_tokens/*.snap`
synchronization, and decode-replay eligibility.

## Slice 1 — FP4, legacy, and `embed_gather` format parity (done)

- **`MXFP4` & `NVFP4` GEMM/GEMV parity:** add `native_gemm_warp`,
  `native_gemm_i8cm_kq`, `native_mrow` (f32 multi-row GEMV), and
  `native_mmv_mrow` (int8 `m=2..16` multi-row GEMV) builds for both formats,
  plus `native_idm_sg` and `native_mmv_idm` builds for `NVFP4`.
- **`Q4_1` prefill parity:** add `native_gemm_warp` and `native_gemm_mmq_wide`
  builds for `Q4_1`.
- **`embed_gather_spv` format parity:** add `Mxfp4`, `Nvfp4`, `Tq1_0`, `Tq2_0`,
  and the 7 grid-table IQ formats (`Iq1S`, `Iq1M`, `Iq2Xxs`, `Iq2Xs`, `Iq2S`,
  `Iq3Xxs`, `Iq3S`) to `embed_gather`.
- **Verified by:** `every_compiled_spv_passes_spirv_val`, `seam_op_parity`
  routes asserting the new kernels dispatch without host fallback, and
  `precision_table.rs` coverage.

## Slice 2 — MoE format and cooperative-matrix expansion (done)

- **Cooperative-matrix `EXPERT_GRID`:** add opt-in int8 WMMA `EXPERT_GRID`
  builds (`native_gemm_i8cm_kq.comp -DEXPERT_GRID`, gated behind
  `moe.coopmat_experts`, default off until measured) for `Q4_K`, `Q6_K`, and
  `MXFP4` (`BM=64` `_xp` and `BM=32` `_xp32` plus `_gfx12` twins), addressing
  the scalar `dp4a` MoE prefill gap recorded in
  [`mxfp4-moe-vulkan-speed`](../backlog/mxfp4-moe-vulkan-speed.md) and
  [`moe-gap-rx7900xtx`](../backlog/moe-gap-rx7900xtx.md).
- **`BN=64` warp GEMM for `out_f % 128 != 0` dense `Q8_0`:** add `-DNARROW_N64`
  (`BN=64`, `BK=64`) `native_gemm_warp_q8_0_n64*` variants so non-128-multiple
  `Q8_0` dense projections (such as `4096x2880` `o_proj` in `gpt-oss-20b`,
  [`mxfp4-moe-vulkan-speed`](../backlog/mxfp4-moe-vulkan-speed.md)) stay on the
  warp GEMM instead of falling back.
- **Bonsai & `TQ2_0` batched MoE and wide MMQ parity:** add batched `moe_mmq`
  (`_xp`, `_xp32`, `_xpg`, `_xpg32`), dense `native_gemm_mmq_tq2_0`, and
  `native_mmv_idm` for Bonsai (`Q2_0`, `PQ2_0`, `Q1_0`, `PQ1_0`, `TQ1_0`,
  `PTQ1_0`) and `TQ2_0` (with `native_gemm_mmq_wide` already covering all six
  Bonsai formats, keeping `moe_mmq_ok` / `moe_mmq_needs_sact` drift tests in
  sync; remaining speed sweeps tracked in
  [`bonsai-gpu-speed`](../backlog/bonsai-gpu-speed.md)).
- **Verified by:** `every_compiled_spv_passes_spirv_val`,
  `moe_coopmat_bonsai_parity` live RX 7900 XTX GPU parity tests,
  `precision_table.rs`, `precision_tokens/*.snap`, and
  `tuning/snapshots/*.toml`.

## Slice 3 — Codebook (`IQ1`/`IQ2`/`IQ3`) and `TQ2_0` prefill/multi-row (done)

- **`IQ2_S` & `IQ3_S`:** add `native_gemm_warp` (wide, narrow, `A_GLOBAL`,
  `SPLIT_K`, plus `_res`/`_srow` twins), `native_gemm_mmq_wide` (`128x64` /
  `128x128`, plain + `_lo`), and `native_mmv_mrow` builds (`native_mrow` /
  `native_mrow_*_m16` already landed in `float-lineup` S6).
- **`IQ1_S`, `IQ1_M`, `IQ2_XXS`, `IQ2_XS`, `IQ3_XXS` non-coopmat prefill
  tiles:** add `native_gemm_mmq_dense_spv` (`mmq_dense`, plain + `_res`) and
  `native_mmv_mrow` builds (`native_mrow` / `native_mrow_*_m16` already landed
  in `float-lineup` S6). Without cooperative matrices (Intel Xe1, NVIDIA MX550,
  Raphael iGPU), a `Linear` in these formats previously fell back to one-row
  GEMV per row because `native_gemm_mmq_dense_spv` covered only `IQ2_S` and
  `IQ3_S` of the `IQ2`/`IQ3` family; record `IQ2_XXS` and `IQ3_XXS` prefill
  timings on those three devices once built (see also
  [`iq1-gemv-slow-mx550`](../backlog/iq1-gemv-slow-mx550.md)).
- **`TQ2_0` prefill and multi-row:** `native_gemm_mmq_dense_spv` (landed in
  Slice 2), `native_mrow` / `native_mrow_*_m16` (landed in `float-lineup` S6),
  and `native_mmv_mrow` builds.
- **Verified by:** `every_compiled_spv_passes_spirv_val`,
  `codebook_prefill_parity` live RX 7900 XTX GPU parity tests,
  `precision_table.rs`, `precision_tokens/*.snap`, and
  `tuning/snapshots/*.toml`.

## Slice 4 — Next-gen vendor extensions (done except gated RDNA4 FP8 KV)

All kernels in this slice are **opt-in, `spirv-val`- and parity-gated, and
default off until validated on target hardware**, following the one-writer rule
in [`nextgen-vulkan-capabilities`](../backlog/nextgen-vulkan-capabilities.md)
(see also [`nvidia-coopmat2-unrun`](../backlog/nvidia-coopmat2-unrun.md) and
[`untested-hardware-kernels`](../backlog/untested-hardware-kernels.md)):

- **`VK_NV_cooperative_matrix2`:** F16, BF16, and K-quant (`Q4_K`/`Q6_K`/int8
  per-element rescale) GEMMs, MoE expert GEMM, `hd=64`/`256`/`512` flash
  attention, and MLA (`576/512`) flash attention.
- **`VK_NV_cooperative_vector`:** quantized (`Q8_0`/`Q4_K`/INT8/FP8) GEMVs
  paired with F32 or scaled-input overflow protection for large activations past
  65504
  ([`nextgen-vulkan-capabilities`](../backlog/nextgen-vulkan-capabilities.md),
  [`gpu-large-activation-overflow`](../backlog/gpu-large-activation-overflow.md)).
- **Intel Arc/Xe2 XMX `_cm8` (`8×8×16`) format expansion:** extend `_cm8`
  cooperative-matrix builds beyond `Q4_K`/`Q6_K`/`Q8_0` to `F16`, `BF16`,
  `Q4_0`, `Q5_0`, `Q5_1`, `Q2_K`, `Q3_K`, `Q5_K`, `IQ4_NL`, `IQ4_XS`, `MXFP4`,
  `NVFP4`, and Bonsai formats.
- **RDNA4 FP8 KV cache (gated on owner decision):** requires a `DType`,
  `parse_kv_dtype`, store path, CPU reference, FP8 tolerance emulation, and
  Vulkan attention readers; do not implement until the owner approves
  [`rdna4-matrix-units`](../backlog/rdna4-matrix-units.md) items 3–4.

## Slice 5 — Frontier decode-replay (`_dyn`) and op parity (done)

- **`_dyn` replay kernels for frontier indexing and attention ops:** add `_dyn`
  replay builds and recorder eligibility for `Op::LightningIndexer`,
  `Op::LightningIndexerCand`, `Op::MsaIndexer`, `Op::MsaAttention`,
  `Op::IndexPool`, and `Op::IndexPoolSelect`.
- **`F32` / `Bf16` KV cache replay readers:** wire `attn_kv_dyn` and
  `attn_partial_dynac` readers for `F32` and `Bf16` KV caches so
  `store_kv_f32_dyn` and `store_kv_bf16_dyn` are exercised rather than dead
  code.
- **`Op::MoeRoute { dst_scores: Some(_) }`:** support score-buffer emission in
  `Op::MoeRoute`.
- **Verified by:** `every_compiled_spv_passes_spirv_val`,
  `frontier_replay_parity` live RX 7900 XTX GPU parity tests,
  `precision_table.rs`, `precision_tokens/*.snap`, `spec_tests`, and
  `subgroup::tests`.
