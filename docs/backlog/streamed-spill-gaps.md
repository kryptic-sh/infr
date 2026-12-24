# Unverified paths of the streamed-spill, PR 113-116 and `mmv_mw.moe_float` slices

2026-11-26.

**Kind:** work raised and not finished (coverage gaps).

A spill decided after the load and the forks of `infr serve --parallel` are
checked beside a tier already sized without them:
`docs/plan/15-kv-disk-store.md`, "Where the order holds today (R0)", holds that
work (its R1, the ledger).

- **Seen and not investigated:** SmolLM3-3B Q4_K_M on the RX 7900 XTX with
  `INFR_VRAM_LIMIT=3g INFR_CACHE=1g INFR_KV_OVERFLOW=1 --ctx 32768` fails on the
  VRAM guard ("205.5 MiB requested + 2.79 GiB already in use > 2.75 GiB budget")
  instead of spilling the cache. Whether it failed the same before the R0 change
  was not run. Not re-checked after `2a9e1f2e` (overflow on by default) and
  `778ebeb1`.
- **The dense call site's wiring is covered only by the ignored test.**
  `seam::price_host_tier` is what both placement and the non-ignored order test
  call, so the order inside it fails a CI test when broken; the dense call site
  in `vulkan_moe_binder` (the one that builds `dense_host`) regressing to `None`
  for the spill, or to no host-memory reading, would pass CI and fail only
  `a_streamed_spill_is_priced_before_an_automatic_host_tier`.
- Not run: Metal and Windows. The R0 real-model test needs `systemd-run --user`
  to limit host memory and skips without it.

Not verified in the follow-ups to PRs 113-116 (one KV format resolver,
`seam::kv_ladder_fmts`; per-block `head_count_kv`; the eager rope grid): no
Qwen3.5 GGUF with a per-block `head_count_kv` array was available, so the array
path ran on synthetic fixtures only (both cached Qwen3.5 files write the
scalar); the NextN block's entry is held to the attention blocks' count, which
no real file has confirmed; Metal's coupled-f16 clamp moved into the resolver
unrun on Metal; the rope grid change was not measured for prefill.

Not verified for `mmv_mw.moe_float`, now on by default (slice `54448f08` and the
default flip after it): the pipeline and tensor-parallel paths refuse a MoE
model (`dense_multi_gpu_guard`), so the switch cannot reach them; the
expert-parallel path was exercised only (Qwen3-30B-A3B, two ranks on the RX 7900
XTX and the integrated GPU: the same 40 greedy tokens as a single-device run,
with the switch on and off), not checked for which kernels its segments build;
`expert_parallel_matches_single_device` skipped for host memory, and
ERNIE-4.5-21B-A3B is refused by expert parallelism (shared expert). The MTP
draft head keeps int8 GEMVs with the switch on (a choice, not checked for effect
on acceptance). Nothing ran on Windows or Metal.
