# No tolerance-gate run reaches the split-K flash prefill

2026-11-30.

**Kind:** coverage gap, found by reading; the one-split half is not confirmed by
a kernel list. The coopmat flash prefill splits the keys only from
`attn_flash.min_kv` (4096) keys: `AttnSplit::count`
(`crates/infr-vulkan/src/tuning.rs`) returns one split when `kv < min_kv`, or
when the grid is already `full_wg` (1024) workgroups. The gate's prompts are at
most 185 tokens (`gate::PROMPTS`; 180 for the synthetic models), so every gate
run prefills at one split, and the split-K partials and their
`attn_flash_combine` merge over 2 to 8 splits, which Qwen3-1.7B takes at d8192
and beyond, are held only by op tests (the CPU check at a forced four splits,
and `attn_flash_warp_bm32_matches_bm64_bitwise` against the other tile).

Read from `adapter/lower/attention/route.rs` (`flash_geom`), a prefill chunk
takes the flash tier at 64 or more rows with hd 128, a causal mask, the standard
scale, f16 coopmat and a cache that covers the 64-key padded read.
ERNIE-4.5-0.3B and Qwen3-0.6B have hd 128 (their GGUF `attention.key_length`),
so their long prompt (182 to 185 tokens) on the `gpu` and `gpu-float*`
configurations (one default chunk) should take `attn_flash_warp`, or
`attn_flash_warp_bm32` where a row forces it, as `docs/testing/gpu-tolerance.md`
says. `gpu-ub32` (32-row chunks under 8192 keys) does not. The kernel lists
printed by the 2026-11-30 run on the RX 9060 XT under RADV
(`gpu_seam_tolerance_float_runs_build_no_int8_kernel`,
`..._moe_decode_float_reaches_moe_models_only`,
`..._nocoopmat_runs_build_no_coopmat_gemm`) show no `attn_flash*`, but each of
those tests runs prompt 1 (36 tokens) for 4 steps, below the 64-row floor, so
they neither show nor contradict the long prompt's path.

To do:

1. Confirm the one-split path on the card: a `gpu_seam_tolerance_qwen3` run with
   `INFR_TOL_ROWS=1 INFR_TOL_PROMPTS=2` (the long prompt only) prints each
   configuration's kernel list.
2. Give the gate a split-K flash case: a forced configuration that pins
   `attn_flash.splits` (2 and 8) on the long prompt, scored against the same
   rows, reaches the partial-and-combine path at the gate's lengths without a
   4096-token prompt. A prompt past 4096 tokens would test the policy itself, at
   the cost of a much longer CPU reference.
