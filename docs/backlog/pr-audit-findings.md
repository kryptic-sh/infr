# Findings the second pass over the 2026-11 pull requests left open

2026-11-26.

Findings of the second review pass over PRs #111 to #118 and our follow-up
commits from `1b292bb5` on, none fixed yet.

**Left from #113, #114, #116 and our follow-up (`f492c19a`, `fc8511e4`):**

- **LFM3's `head_count_kv` refuses a negative entry as `holds I64(-1)`**
  (`lfm3_layer_kinds`), where the other readers say "must be positive"; it is
  refused either way. Its zeros are layer markers, so "positive" would misstate
  that key.

To fix:

1. **Older, lower:** the Vulkan prefill's `kvdeq_k`/`kvdeq_v` scratch for a
   non-f16 KV side (two buffers of two bytes an element, up to the full context)
   is priced by nothing (about 128 MiB for Qwen3-14B at 32768 tokens; not
   checked whether `ACT_RESERVE_PAD` absorbs it); the multi-GPU backends' names
   fail `kv_ladder_fmts`'s backend check, so a named KV format silently
   allocates f16 there.

**Left from #111, #115, our rope follow-up and our MoE outlier-quantizer
commits:**

- **Plain `Recorder::dispatch` sites whose 1-D count can pass the guaranteed
  65,535 at a real shape, not changed** (each runs only where the tier is taken;
  RADV reports an x limit of 4,294,967,295, so nothing here can show a failure):
  the int8-coopmat prefill GEMMs (`matmul_i8cm_*`, `m/128 * n/16` workgroups:
  114,688 at an 8192-row chunk of a 28,672-wide FFN); the f16 coopmat GEMMs
  (`matmul_native_off`, `_f16a`, `_f32a`, `matmul_f8cm_*`, `matmul_bf16cm`, at
  most `m/64 * n/64`: 57,344 there, past the limit only above an 8192-row
  chunk); `matmul_native_cm8` (the Arc opt-in tier, on ANV, which enforces the
  minimum) at a multi-row lm_head; the flash-attention prefill's combine
  (`mpad * nh`, 524,288 at 8192 rows of 64 heads) and `tile_wg`; the split-KV
  combine in `attn_kv_split_impl` (`rows * nh * 4`, past the limit once
  `rows * nh` passes 16,383; whether that path takes so many rows was not
  checked). The fix is `dispatch_wide` plus the flat-index rebuild in each
  shader, which most of these do not have.
- **`moe_ep_band_remap` still records through plain `dispatch`:** its shader
  indexes by `gl_GlobalInvocationID.x`, so it cannot take `dispatch_wide`'s
  split without a shader change. Correctly sized it passes the limit only past
  4,194,240 assignments (a 524,288-row chunk at top-8).
- **Not reproduced:** the old remap's 65,536-workgroup grid at an 8192-row top-8
  chunk was shown by arithmetic, not on a device that enforces the minimum (no
  such device here). The resized remap was run on a real model only at world=1
  (Qwen3-30B-A3B Q4_K_M, `INFR_EXPERT_PARALLEL=Vulkan0`, greedy text the same
  with the old and new sizing); world=2 on a real model was not run, since the
  integrated GPU here lost the device holding the replicated 30B model before
  (`ep_matches_single_device_synthetic` covers world=2 on tiny experts).

- **A recorder dropped without `finish` leaks its segment timestamp pool:**
  under the validation layer,
  `embed_gather_refuses_a_forced_fold_on_an_unaligned_row`,
  `moe_topk_refuses_above_the_expert_ceiling` and
  `moe_topk_refuses_groups_it_cannot_route` each end in
  `VUID-vkDestroyDevice-device-05137`, "1 leaked objects … VkQueryPool", on both
  GPUs, on `5135b8b5` as well. Each test gets a refusal from a recorder op and
  drops the `Recorder` unfinished; `Recorder` has no `Drop`, and
  `seg_query_pool` is destroyed only on the finish and discard paths. Whether a
  production error path drops a recorder the same way was not checked.

To fix:

2. **Builds no op-level test dispatches:** `native_gemm_mmq_q4k_xpg` (the paged
   64-row tile); the dense resident and `_streamed` builds are held to the host
   only at a loose bound and to each other bit for bit, on shared staging code;
   `moe_ffn_batched_experts_hi_switch` reaches one `_hi` tile at one superblock;
   nothing tests the layer-span `part_of_routed` mark in the seam's graph
   builder.
3. **To re-measure:** the cost of `quant_q8.experts_hi` (changelog and
   `docs/internals/int8-activations.md`, "Speed") was measured before PR #111,
   which adds prefetch registers to the `_hi` builds. The changelog entry for PR
   #111 says "instead of byte by byte", which is true of the scales only;
   activations and nibbles were word loads already.

**Left from #112, #117, #118 and their follow-ups (read, nothing run on a
GPU):**

Not looked at in the third part: the tolerance-doc and harness edits of
`022f34c9`; whether resident buffers and streamed arena slots leave the few
bytes of tail slack the Q4_0 decoder reads past a weight's last block (the same
pattern the existing word-load decoders use); `cancel_on_hangup`, `arm_deadline`
and `DoneGuard` beyond their call sites; the Metal backend; the CI workflow
edits.
