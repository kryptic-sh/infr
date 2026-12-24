# Pager survey leftovers: MoE touch costs, test-only GPU pager surface, MoE DRAM policy

2026-11-13.

Findings of the 2026-11-13 pager survey (`docs/plan/06-pager-eviction.md`, "What
the survey found") that are not fixed, each re-read at its site on 2026-11-13;
what is inference is said.

- **Split-path ids are not deduplicated.** On a small-m `MoeFfn` with an absent
  expert, `execute_paged_moe` (`adapter/paged_moe.rs`) downloads the router's
  ids buffer and passes all `rows × n_used` entries to `stage_and_window` as
  they are. A repeated expert is a same-batch VRAM hit (`moe_tier_parity`'s
  `a_repeated_expert_is_staged_once` pins that it reaches the host tier once),
  but each repeat is still a `Pager::touch` and counts as a hit in
  `paging.stats`, so the hit rate on that path is inflated by repeats. Only rows
  above one can repeat an expert (one row's top-k is distinct — inferred from
  top-k, not checked in the router shader). Listed with the plan's small items.
- **A wholly resident layer's experts all rank as used, routed or not.** The
  cost is gone (`all_resident` and `touch_all_hits` are one call per layer and
  role: a block group in `Pager`, `pager::groups`), but the policy was kept on
  purpose: a group touch is defined as an MRU touch of every member in id order,
  and the recorded Qwen3-30B-A3B runs (18 GB and 4 GB/12 GB budgets) make
  identical eviction decisions before and after. So after a fast-path token
  every expert of the layer ranks above anything used earlier, in id order, and
  a miss that reaches such a layer takes its lowest-numbered expert, not its
  least-routed one. Ranking by routed use needs the routed ids on the host — the
  readback the fast path exists to avoid — or a usage record the GPU writes and
  the host reads later, off the critical path. Needs a decision, after a `sim`
  comparison on an almost-resident trace whether any other ranking misses less
  there; none was run.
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
  tier. Listed with the plan's small items.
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
  routing trace; the plan's two-tier simulator is the instrument. One data
  point, from `infr run` on Qwen3-30B-A3B-Q4_K_M (7900 XTX, `paging.cache=4g`,
  `paging.dram=1g`, greedy, 32 tokens): the host tier, smaller than VRAM there,
  had no hits at all. A DRAM tier smaller than the VRAM arena may buy nothing
  for MoE; whether auto-sizing should skip it in that case is open.
- **`docs/internals/disk-streaming.md` §3.5 describes a fault-injecting
  in-memory `BlockIo` in `infr-testkit`; none exists.** The tests that inject
  read failures define their own (`hostpager.rs`'s `FakeIo`, `moe_tier_parity`'s
  `BankIo`, `dense_tier_parity`'s `FaultIo`). A shared one is worth building
  when a fourth copy would be needed.
