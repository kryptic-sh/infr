# Pager survey leftovers: MoE touch costs, test-only GPU pager surface, MoE DRAM policy

2026-11-13.

Findings of the 2026-11-13 pager survey (the closed pager-eviction plan) that
are not fixed, each re-read at its site on 2026-11-13; what is inference is
said.

- **Split-path ids are not deduplicated.** On a small-m `MoeFfn` with an absent
  expert, `execute_paged_moe` (`adapter/paged_moe.rs`) downloads the router's
  ids buffer and passes all `rows × n_used` entries to `stage_and_window` as
  they are. A repeated expert is a same-batch VRAM hit (`moe_tier_parity`'s
  `a_repeated_expert_is_staged_once` pins that it reaches the host tier once),
  but each repeat is still a `Pager::touch` and counts as a hit in
  `paging.stats`, so the hit rate on that path is inflated by repeats. Only rows
  above one can repeat an expert (one row's top-k is distinct — inferred from
  top-k, not checked in the router shader).
- **The fast path still copies a LUT window per layer and role per token.**
  `lut_window` writes `n_expert` words into the tape (512 B per layer and role
  on Qwen3-30B-A3B) even when nothing in the layer moved. Considered and
  declined for now: reusing an earlier window would need a per-group residency
  generation plus knowing that the tape region still holds it — the tape cursor
  starts at zero for every `execute_static` call and resets at every
  `sync_stream`, so a window outlives neither. Not measured on its own.
- **`HostPager::fill` clones the block descriptor on every call.** The first
  thing its loop does under the lock is `inner.descs.get(&id).cloned()`, a heap
  copy of the extent list, before the resident check — so hits pay it too.
  `fill` serves the dense host tier and the arena-less (unified-memory) MoE
  tier.
- **Test-only GPU pager surface: `GpuPager::ensure_resident`, `flush_lut`,
  `lut_buffer` and the device LUT.** No production path calls them (the MoE
  execution path reads the LUT tape), but they are how the paged-kernel parity
  binaries fill an arena: `grid_mmq_parity`, `moe_id_gemv_new_formats_parity`,
  `moe_mmq_fp4_parity`, `moe_mmq_q2_0_parity`, `nc_gemm_parity`,
  `pager_gemv_multi_parity`, `pager_gemv_parity`, `pager_mmq_parity`. Deleting
  them means porting each fixture to `touch_staged` under a recorder plus a tape
  window. Meanwhile every `GpuPager` allocates and seeds a device LUT of
  `n_blocks` words that production never reads, and `MoePagerSession::lut` has
  no caller at all.
- **The MoE DRAM tier sees only VRAM misses, and what that costs is not
  measured.** Experts that keep hitting in VRAM age out of DRAM. That frees DRAM
  for experts VRAM does not hold, but an expert hot for a long stretch and then
  evicted from VRAM may have left DRAM too, so its next miss reads the disk
  (`docs/internals/disk-streaming.md` §3.6). Which misses less depends on the
  routing trace; a two-tier simulation, which does not exist, would be the
  instrument. One data point, from `infr run` on Qwen3-30B-A3B-Q4_K_M (7900 XTX,
  `paging.cache=4g`, `paging.dram=1g`, greedy, 32 tokens): the host tier,
  smaller than VRAM there, had no hits at all. A DRAM tier smaller than the VRAM
  arena may buy nothing for MoE; whether auto-sizing should skip it in that case
  is open.
