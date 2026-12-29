# What a request-sized block near the budget leaves unchecked

2026-12-16.

**Tag:** vulkan · pool · **Kind:** consequence of the closed `heapr` S4c, not a
bug found **Evidence:** read from the code (`allocate_fitted`,
`Commit::checked`, `BlockPolicy::block_size` in
`crates/infr-vulkan/src/pool.rs`); no run measured it

When the guard refuses a block that a pooled `GpuOnly` request opens and that is
bigger than the request, the pool plans the allocation again with a shared block
holding exactly the request. One thing is left open that nothing tracks (the
near-budget opens and live-block count question was measured and ruled out on
the MX550; see the closed `heapr` plan, S4c):

- **A right-sized block below `VRAM_GUARD_MIN_ALLOC` is admitted without a
  budget reading.** `Commit::checked` lets a commitment below that size through
  unasked, so after the schedule's block was refused, a request under it opens
  its own block with no check against the budget, as the small allocations of
  their own already are. The overshoot is at most one such block per refused
  opening. Settled by: deciding whether the second attempt should ask the guard
  whatever the size.
